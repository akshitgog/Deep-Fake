"""DINOv2 RGB stream with LoRA (PGC paper Sec. 4.1, RGB Stream).

PGC fix: the release targets "attn.qkv" / "attn.proj", which match no layer in the Hugging Face
Dinov2Model, so only the MLP layers received LoRA. Here the targets use the real HF names, and the
number of wrapped layers is checked against the depth of the model.
"""
import logging
import os

import torch
import torch.nn as nn

from .pgc_core.lora import apply_lora_to_linear_layers, get_lora_params

logger = logging.getLogger(__name__)

ATTENTION_TARGETS = [
    "attention.attention.query",
    "attention.attention.key",
    "attention.attention.value",
    "attention.output.dense",
]
ATTENTION_TARGETS_V5 = [
    "attention.q_proj",
    "attention.k_proj",
    "attention.v_proj",
    "attention.o_proj",
]
MLP_TARGETS = ["mlp.fc1", "mlp.fc2"]

VARIANTS = ("dinov2-small", "dinov2-base", "dinov2-large")


def resolve_local_dino_path(variant: str, pretrained_root: str) -> str:
    if pretrained_root is None:
        raise ValueError("dino_pretrained_root must be set (download facebook/<variant> there first).")
    for cand in (os.path.join(pretrained_root, variant), pretrained_root):
        if os.path.isfile(os.path.join(cand, "config.json")):
            return cand
    raise FileNotFoundError(f"No DINOv2 checkpoint for '{variant}' under {pretrained_root}")


class DinoBackbone(nn.Module):
    """Returns (cls_token [B, D], patch_tokens [B, N, D]) from the last layer (after the final LayerNorm)."""

    def __init__(
        self,
        variant: str = "dinov2-large",
        pretrained_root: str = None,
        lora_rank: int = 8,
        lora_alpha: float = 1.0,
        lora_dropout: float = 0.1,
        gradient_checkpointing: bool = False,
        hf_config=None,
    ):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if hf_config is not None:
            # Randomly initialised model (unit tests only).
            self.model = Dinov2Model(hf_config if isinstance(hf_config, Dinov2Config) else Dinov2Config(**hf_config))
        else:
            if variant not in VARIANTS:
                raise ValueError(f"Unsupported variant {variant!r}; choose from {VARIANTS}")
            path = resolve_local_dino_path(variant, pretrained_root)
            logger.info("[DINO] Loading %s from %s", variant, path)
            self.model = Dinov2Model.from_pretrained(path)

        cfg = self.model.config
        mod_names = [n for n, _ in self.model.named_modules()]
        attn_targets = ATTENTION_TARGETS_V5 if any(n.endswith("attention.q_proj") for n in mod_names) else ATTENTION_TARGETS
        targets = attn_targets + MLP_TARGETS
        self.model, n_wrapped = apply_lora_to_linear_layers(
            self.model, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout,
            target_modules=targets,
        )
        expected = len(targets) * cfg.num_hidden_layers
        if n_wrapped != expected:
            raise RuntimeError(f"LoRA wrapped {n_wrapped} layers, expected {expected} (targets={targets}).")
        logger.info("[DINO] LoRA rank=%d alpha=%.2f on %d linear layers", lora_rank, lora_alpha, n_wrapped)

        # As in PGC: freeze the whole backbone, then re-enable only the LoRA parameters.
        for p in self.model.parameters():
            p.requires_grad = False
        for p in get_lora_params(self.model):
            p.requires_grad = True

        if gradient_checkpointing:
            # Non-reentrant checkpointing is required because the embeddings are frozen.
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        self.embed_dim = cfg.hidden_size
        self.patch_size = cfg.patch_size

    def lora_parameters(self):
        return get_lora_params(self.model)

    def forward(self, rgb: torch.Tensor):
        last = self.model(pixel_values=rgb).last_hidden_state
        return last[:, 0], last[:, 1:]
