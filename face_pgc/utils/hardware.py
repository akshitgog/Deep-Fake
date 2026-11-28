"""Choose the device, precision and memory-saving settings so the same config runs on T4, L4, A10G or A100."""
import logging

import torch

logger = logging.getLogger(__name__)


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"name": "cpu", "mem_gb": 0.0, "capability": (0, 0)}
    p = torch.cuda.get_device_properties(0)
    return {"name": p.name, "mem_gb": p.total_memory / 1024**3, "capability": (p.major, p.minor)}


def resolve_precision(requested: str = "auto") -> str:
    """bf16 needs native support (compute capability >= 8: A100, L4, A10G). T4 falls back to fp16 + GradScaler.
    (torch.cuda.is_bf16_supported() can report True on a T4 through emulation, which is slow, so the capability is checked directly.)"""
    if requested != "auto":
        return requested
    info = gpu_info()
    if info["name"] == "cpu":
        return "fp32"
    return "bf16" if info["capability"][0] >= 8 else "fp16"


def resolve_grad_checkpointing(requested="auto", threshold_gb: float = 40.0) -> bool:
    if requested != "auto":
        return bool(requested)
    info = gpu_info()
    return info["name"] != "cpu" and info["mem_gb"] < threshold_gb


def autocast_dtype(precision: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)


def describe() -> str:
    i = gpu_info()
    return f"{i['name']} ({i['mem_gb']:.1f} GB, sm{i['capability'][0]}{i['capability'][1]})"
