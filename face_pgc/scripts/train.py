"""Train one pipeline/seed. The control flow mirrors PGC/train.py:

    parse options -> set_seed -> logging -> trainer + dataloader -> setup_scheduler
    -> for epoch: for batch: trainer.set_input(batch); trainer.optimize_parameters()
       -> trainer.finalize_epoch() -> trainer.eval(); evaluate; save; trainer.train()

Additions: resume from last.pth, the three stopping rules, validation-only checkpoint selection,
and a STATUS file that run_queue.py reads.

Run from the repo root:  python -m face_pgc.scripts.train --config p3 --seed 0
Exit codes: 0 done | 2 stopped by time budget or SIGTERM (resumable) | 3 diverged
"""
import argparse
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader

from ..data.cache import ClipCache
from ..data.datasets import ClipDataset, FrameDataset
from ..data.samplers import make_balanced_sampler
from ..engine.checkpoint import load_checkpoint, load_trainable_state_dict, save_checkpoint
from ..engine.early_stop import DivergenceGuard, EarlyStopper, TimeBudget
from ..engine.evaluate import balanced_bce, predict_videos, summarize
from ..engine.trainer import FacePGCTrainer
from ..models import build_model, is_temporal
from ..utils.config import apply_overrides, load_config
from ..utils.hardware import describe, gpu_info, resolve_grad_checkpointing, resolve_precision
from ..utils.metrics import format_metrics
from ..utils.seed import set_seed, worker_init_fn

logger = logging.getLogger("face_pgc.train")
_STOP = {"flag": False}


def _on_sigterm(signum, frame):            # spot / interruptible machine being reclaimed
    _STOP["flag"] = True


def setup_logging(run_dir: str):
    os.makedirs(run_dir, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    for h in (logging.FileHandler(os.path.join(run_dir, "train.log")), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)


def write_status(run_dir: str, status: str, **info):
    with open(os.path.join(run_dir, "STATUS"), "w") as f:
        json.dump({"status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **info}, f)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001 - not a git checkout
        return "unknown"


def run_dir_for(cfg: dict) -> str:
    return os.path.join(cfg["paths"]["outputs"], cfg["name"], f"seed{cfg['seed']}")


def resolve_batching(cfg: dict, temporal: bool):
    """Choose the micro-batch so that micro x accumulation = effective_batch_frames on any GPU."""
    t = cfg["train"]
    frames_per_sample = cfg["data"]["n_frames"] if temporal else 1
    micro = t["micro_batch"]
    if micro == "auto":
        mem = gpu_info()["mem_gb"]
        if temporal:
            micro = 4 if mem >= 40 else 2 if mem >= 22 else 1
        else:
            micro = 32 if mem >= 40 else 16 if mem >= 22 else 8
    micro = int(micro)
    eff = int(t["effective_batch_frames"])
    if eff % (micro * frames_per_sample) != 0:
        raise ValueError(f"effective_batch_frames={eff} not divisible by micro_batch*frames={micro * frames_per_sample}")
    return micro, eff // (micro * frames_per_sample)


def num_workers(cfg) -> int:
    n = cfg["data"]["num_workers"]
    return min(8, os.cpu_count() or 1) if n == "auto" else int(n)


def evaluate_split(model, dataset, device, cfg, precision):
    df = predict_videos(model, dataset, device, batch_size=int(cfg["eval"]["batch_size"]),
                        num_workers=num_workers(cfg), precision=precision)
    return df, balanced_bce(df), summarize(df, threshold=0.5)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Face-PGC training")
    ap.add_argument("--config", required=True, help="config name (p1, p2, p3, p3_mean, p4, sanity) or path")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.lr=1e-4 pipeline=p1")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--init-from", default=None,
                    help="optional best.pth/last.pth to warm-start weights on a new dataset size (ignored if last.pth exists)")
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    run_dir = args.run_dir or run_dir_for(cfg)
    setup_logging(run_dir)
    signal.signal(signal.SIGTERM, _on_sigterm)

    temporal = is_temporal(cfg["pipeline"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = resolve_precision(cfg["train"]["precision"])
    cfg["model"]["gradient_checkpointing"] = resolve_grad_checkpointing(cfg["model"]["gradient_checkpointing"])
    micro, accumulation = resolve_batching(cfg, temporal)
    cfg["resolved"] = {"device": describe(), "precision": precision, "micro_batch": micro,
                       "accumulation_steps": accumulation, "git_commit": git_commit(),
                       "init_from": args.init_from}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    logger.info("Run dir: %s\n%s", run_dir, json.dumps(cfg, indent=2))
    write_status(run_dir, "running")

    set_seed(int(cfg["seed"]))

    # ---------------- data ----------------
    Dataset = ClipDataset if temporal else FrameDataset
    size = int(cfg["data"]["image_size"])
    train_ds = Dataset(ClipCache(cfg["paths"]["cache_dir"], "train"), train=True, image_size=size)
    val_ds = Dataset(ClipCache(cfg["paths"]["cache_dir"], "val"), train=False, image_size=size)
    logger.info("Train samples: %d | Val videos: %d", len(train_ds), len(val_ds.cache))

    # ---------------- model + trainer ----------------
    model = build_model(cfg).to(device)
    trainer = FacePGCTrainer(cfg, model, device, precision, accumulation)
    batches_per_epoch = len(train_ds) // micro                       # drop_last, as in PGC
    opt_steps_per_epoch = math.ceil(batches_per_epoch / accumulation)
    max_epochs = int(cfg["train"]["max_epochs"])
    trainer.setup_scheduler(max_epochs * opt_steps_per_epoch, float(cfg["train"]["warmup_frac"]),
                            float(cfg["train"]["eta_min_frac"]))

    es_cfg, dv_cfg = cfg["train"]["early_stopping"], cfg["train"]["divergence"]
    stopper = EarlyStopper(es_cfg["patience"], es_cfg["min_delta"], mode="min")
    guard = DivergenceGuard(dv_cfg["factor"], dv_cfg["ema"], dv_cfg["warmup"])
    budget = TimeBudget(cfg["train"]["max_minutes"])
    best_auc, start_epoch, history = -math.inf, 0, []

    last_path, best_path = os.path.join(run_dir, "last.pth"), os.path.join(run_dir, "best.pth")
    if os.path.isfile(last_path):
        state = load_checkpoint(last_path)
        load_trainable_state_dict(model, state["model"])
        trainer.load_state_dict(state["trainer"])
        stopper.load_state_dict(state["stopper"])
        guard.load_state_dict(state["guard"])
        best_auc, start_epoch, history = state["best_auc"], state["epoch"], state["history"]
        logger.info("Resumed from %s at epoch %d (best val AUC %.4f)", last_path, start_epoch, best_auc)
        if stopper.should_stop or start_epoch >= max_epochs:
            logger.info("Run already finished (%s).", "early stopping" if stopper.should_stop else "max_epochs reached")
            write_status(run_dir, "done", best_val_auc=best_auc)
            return 0
    elif args.init_from:
        init_state = load_checkpoint(args.init_from)
        load_trainable_state_dict(model, init_state["model"])
        logger.info("Initialized trainable weights from %s (fresh optimizer & schedule)", args.init_from)

    def save_last(epoch, finished=False):
        save_checkpoint(last_path, model, trainer, epoch=epoch, best_auc=float(best_auc), history=history,
                        stopper=stopper.state_dict(), guard=guard.state_dict(), finished=finished)

    def run_validation(tag):
        nonlocal best_auc
        trainer.eval()
        t0 = time.time()
        df, val_loss, summ = evaluate_split(model, val_ds, device, cfg, precision)
        eval_sec = time.time() - t0
        auc = summ["overall"]["auc"]
        df.to_csv(os.path.join(run_dir, f"val_scores_{tag}.csv"), index=False)
        rec = {"tag": tag, "val_loss": val_loss, "val_auc": auc, "val_ap": summ["overall"]["ap"],
               "optimizer_steps": trainer.optimizer_steps, "eval_sec": eval_sec}
        history.append(rec)
        logger.info("[val %s] loss=%.4f | %s", tag, val_loss, format_metrics(summ["overall"]))
        if auc > best_auc:
            best_auc = auc
            save_checkpoint(best_path, model, None, tag=tag, val_auc=float(auc), val_loss=float(val_loss))
            logger.info("New best val AUC %.4f -> best.pth", auc)
        stopper.step(val_loss)
        trainer.train()
        return eval_sec

    # ---------------- training loop (PGC structure) ----------------
    timing = {"batch_sec": [], "eval_sec": None}
    exit_code, status = 0, "done"
    trainer.train()
    for epoch in range(start_epoch, max_epochs):
        # Augmentation randomness depends only on (seed, epoch), so a resumed epoch replays exactly.
        set_seed(int(cfg["seed"]) * 1000 + epoch)
        loader = DataLoader(train_ds, batch_size=micro, sampler=make_balanced_sampler(train_ds, cfg["seed"], epoch),
                            num_workers=num_workers(cfg), pin_memory=device.type == "cuda", drop_last=True,
                            worker_init_fn=worker_init_fn, persistent_workers=False)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_real = n_seen = 0
        t_prev = time.time()
        stop_now = None
        for batch in loader:
            trainer.set_input(batch)
            loss = trainer.optimize_parameters()
            now = time.time()
            timing["batch_sec"].append(now - t_prev)
            t_prev = now
            n_real += int((batch["label"] == 0).sum())
            n_seen += len(batch["label"])
            if guard.update(loss):
                stop_now = ("diverged", guard.reason)
                break
            if trainer.total_steps % int(cfg["train"]["log_every"]) == 0:
                logger.info("Epoch %d | batch %d | opt step %d | loss %.4f | lr %.2e | real frac %.2f",
                            epoch, trainer.current_step, trainer.optimizer_steps, loss,
                            trainer.optimizer.param_groups[0]["lr"], n_real / max(1, n_seen))
            if budget.exceeded or _STOP["flag"]:
                stop_now = ("stopped", "time budget" if budget.exceeded else "SIGTERM")
                break

        if stop_now and stop_now[0] == "diverged":
            logger.error("Divergence guard: %s. Marking run as diverged.", stop_now[1])
            write_status(run_dir, "diverged", reason=stop_now[1], best_val_auc=best_auc)
            return 3
        if stop_now:
            # The partial epoch is discarded; resuming restarts this epoch with the same sampler order.
            logger.warning("Stopping (%s) during epoch %d; resume restarts this epoch.", stop_now[1], epoch)
            write_status(run_dir, "stopped", reason=stop_now[1], epoch=epoch, best_val_auc=best_auc)
            return 2

        trainer.finalize_epoch()
        eval_sec = run_validation(f"epoch{epoch}")
        timing["eval_sec"] = eval_sec
        peak = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
        bs = sorted(timing["batch_sec"][5:] or timing["batch_sec"])
        with open(os.path.join(run_dir, "timing.json"), "w") as f:
            json.dump({"pipeline": cfg["pipeline"], "device": describe(), "micro_batch": micro,
                       "frames_per_batch": micro * (cfg["data"]["n_frames"] if temporal else 1),
                       "median_batch_sec": bs[len(bs) // 2], "val_eval_sec": eval_sec,
                       "val_frames": len(val_ds.cache) * val_ds.cache.n_frames, "peak_mem_gb": peak}, f, indent=2)
        logger.info("Epoch %d done | peak GPU mem %.1f GB | median batch %.3fs", epoch, peak, bs[len(bs) // 2])

        finished = stopper.should_stop or epoch + 1 == max_epochs
        save_last(epoch + 1, finished=finished)
        if stopper.should_stop:
            logger.info("Early stopping: val loss has not improved for %d evaluations.", stopper.patience)
            break

    write_status(run_dir, status, best_val_auc=best_auc)
    logger.info("Training finished. Best val AUC: %.4f", best_auc)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
