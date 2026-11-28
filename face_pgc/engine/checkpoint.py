"""Small, safe, resumable checkpoints.

Only trainable parameters and buffers are saved (LoRA, residual stream incl. BatchNorm statistics, heads,
lambda, temporal module). The frozen DINOv2 weights are reloaded from the pretrained folder, so a
checkpoint is tens of MB instead of over a GB. Files are written atomically (tmp + rename), so an
interrupted save can't corrupt the previous checkpoint, and loaded with weights_only=True.
"""
import os

import torch


def trainable_state_dict(model: torch.nn.Module) -> dict:
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k not in frozen}


def load_trainable_state_dict(model: torch.nn.Module, state: dict) -> None:
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if k not in frozen]
    if bad_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing[:5]} unexpected={list(unexpected)[:5]}")


def save_checkpoint(path: str, model, trainer=None, **extra) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {"model": trainable_state_dict(model), **extra}
    if trainer is not None:
        state["trainer"] = trainer.state_dict()
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=True)
