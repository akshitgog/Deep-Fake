"""Model construction from a config dict."""
from .backbone import DinoBackbone
from .pipelines import FacePGCNetwork
from .temporal import TemporalPGC

PIPELINES = {
    "p1": dict(use_residual=False, use_pgcm=False, aggregation="lse"),
    "p2": dict(use_residual=True, use_pgcm=False, aggregation="lse"),
    "p3": dict(use_residual=True, use_pgcm=True, aggregation="lse"),
    "p3_mean": dict(use_residual=True, use_pgcm=True, aggregation="mean"),
    "p4": dict(use_residual=True, use_pgcm=True, aggregation="lse"),
}


def is_temporal(pipeline: str) -> bool:
    return pipeline == "p4"


def build_model(cfg: dict, hf_config=None):
    pipeline = cfg["pipeline"]
    if pipeline not in PIPELINES:
        raise ValueError(f"Unknown pipeline {pipeline!r}; choose from {list(PIPELINES)}")
    m = cfg["model"]
    backbone = DinoBackbone(
        variant=m["dino_variant"],
        pretrained_root=m.get("dino_pretrained_root"),
        lora_rank=int(m["lora_rank"]),
        lora_alpha=float(m["lora_alpha"]),
        lora_dropout=float(m["lora_dropout"]),
        gradient_checkpointing=bool(m.get("gradient_checkpointing", False)),
        hf_config=hf_config,
    )
    net = FacePGCNetwork(
        backbone,
        tau_rgb=float(m["tau_rgb"]),
        tau_res=float(m["tau_res"]),
        **PIPELINES[pipeline],
    )
    if is_temporal(pipeline):
        t = m["temporal"]
        net = TemporalPGC(
            net, n_frames=int(cfg["data"]["n_frames"]), d_model=int(t["d_model"]),
            n_layers=int(t["n_layers"]), n_heads=int(t["n_heads"]), dropout=float(t["dropout"]),
        )
    return net


__all__ = ["DinoBackbone", "FacePGCNetwork", "TemporalPGC", "PIPELINES", "build_model", "is_temporal"]
