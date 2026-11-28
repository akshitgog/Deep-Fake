# Derived from PGC/engine/trainer.py (Apache-2.0, see face_pgc/NOTICE).
# The step logic is kept: AdamW over get_trainable_params(); BCEWithLogitsLoss with manual label smoothing
# y*(1-eps) + eps/2; loss / accumulation_steps; gradient clipping before optimizer.step(); and the
# set_input / optimize_parameters / finalize_epoch call structure.
# Fixes compared with PGC:
#   * The schedule length is counted in OPTIMIZER steps (PGC used the number of batches, so after
#     100 epochs the learning rate had only decayed to ~85% of its start value).
#   * finalize_epoch also steps the scheduler and resets the accumulation counter, so accumulation
#     groups stay aligned with epoch boundaries.
#   * Mixed precision: bf16 autocast, or fp16 + GradScaler on GPUs without native bf16 (T4).
import logging
import math

import torch
import torch.nn as nn

from ..utils.hardware import autocast_dtype

logger = logging.getLogger(__name__)


class FacePGCTrainer:
    def __init__(self, cfg: dict, model: nn.Module, device: torch.device, precision: str, accumulation_steps: int):
        t = cfg["train"]
        self.cfg = cfg
        self.model = model
        self.device = device
        self.label_smoothing = float(t["label_smoothing"])
        self.accumulation_steps = int(accumulation_steps)
        self.max_grad_norm = float(t["max_grad_norm"])
        self.precision = precision
        self.amp_dtype = autocast_dtype(precision) if device.type == "cuda" else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16" and device.type == "cuda"))

        self.params = model.get_trainable_params()
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in self.params)
        logger.info("[Trainer] Total params: %s | Trainable: %s (%.2f%%)", f"{total:,}", f"{trainable:,}",
                    100.0 * trainable / max(1, total))

        if t["optim"] != "adamw":
            raise ValueError("train.optim must be 'adamw'")
        self.optimizer = torch.optim.AdamW(self.params, lr=float(t["lr"]), betas=(0.9, 0.999),
                                           weight_decay=float(t["weight_decay"]))
        self.scheduler = None
        self.loss_fn = nn.BCEWithLogitsLoss()

        self.total_steps = 0          # batches seen (PGC's total_steps)
        self.current_step = 0         # batches inside the current epoch
        self.optimizer_steps = 0
        self.input_imgs = self.labels = self.output = self.loss = None

    # ------------------------------------------------------------------ schedule
    def setup_scheduler(self, total_optimizer_steps: int, warmup_frac: float = 0.05, eta_min_frac: float = 0.01):
        total = max(1, int(total_optimizer_steps))
        warmup = int(round(total * warmup_frac))

        def lr_lambda(step):
            if warmup > 0 and step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return eta_min_frac + (1 - eta_min_frac) * 0.5 * (1 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.scheduler_total = total
        logger.info("[Trainer] Cosine schedule over %d optimizer steps (warmup %d, eta_min %.0f%% of lr)",
                    total, warmup, 100 * eta_min_frac)

    # ------------------------------------------------------------------ modes
    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    # ------------------------------------------------------------------ steps
    def set_input(self, batch: dict):
        self.input_imgs = batch["image"].to(self.device, non_blocking=True)
        self.labels = batch["label"].to(self.device).float()

    def _forward(self):
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            logits = self.model(self.input_imgs)
        self.output = logits.view(-1, 1).float()

    def optimize_parameters(self) -> float:
        self.current_step += 1
        self.total_steps += 1
        self._forward()
        labels_smooth = self.labels * (1.0 - self.label_smoothing) + self.label_smoothing / 2.0
        loss = self.loss_fn(self.output.squeeze(1), labels_smooth)
        self.loss = loss
        self.scaler.scale(loss / self.accumulation_steps).backward()
        if self.current_step % self.accumulation_steps == 0:
            self._optimizer_step()
        return float(loss.detach())

    def _optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() >= scale_before and self.scheduler is not None:
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer_steps += 1

    def finalize_epoch(self):
        if self.current_step % self.accumulation_steps != 0:
            self._optimizer_step()
        self.current_step = 0

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "scaler": self.scaler.state_dict(),
            "total_steps": self.total_steps,
            "optimizer_steps": self.optimizer_steps,
        }

    def load_state_dict(self, state: dict):
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        self.total_steps = int(state["total_steps"])
        self.optimizer_steps = int(state["optimizer_steps"])
