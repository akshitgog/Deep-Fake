"""Video-level prediction and metrics (as in PGC/engine/evaluator.py: sigmoid scores, metrics per subset, macro mean).

P1–P3: the video logit is the mean of the frame logits.  P4: the model's own clip logit.
A "subset" is one FF++ manipulation method: its fakes scored against ALL real videos in the split.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.ffpp_index import METHODS
from ..utils.hardware import autocast_dtype
from ..utils.metrics import compute_all_metrics, compute_mean_metrics


@torch.no_grad()
def predict_videos(model, dataset, device, batch_size=32, num_workers=4, precision="fp32") -> pd.DataFrame:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    amp = autocast_dtype(precision) if device.type == "cuda" else None
    sums = np.zeros(len(dataset.cache), dtype=np.float64)
    counts = np.zeros(len(dataset.cache), dtype=np.int64)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            logits = model(x)
        logits = logits.float().view(-1).cpu().numpy()
        vids = batch["video_idx"].numpy()
        np.add.at(sums, vids, logits)
        np.add.at(counts, vids, 1)
    if (counts == 0).any():
        raise RuntimeError("Some videos received no predictions")
    rows = dataset.cache.rows
    df = pd.DataFrame({
        "video_id": [r["video_id"] for r in rows],
        "label": [r["label"] for r in rows],
        "method": [r["method"] for r in rows],
        "pair_id": [r["pair_id"] for r in rows],
        "logit": sums / counts,
    })
    df["score"] = 1.0 / (1.0 + np.exp(-df["logit"]))
    return df


def balanced_bce(df: pd.DataFrame) -> float:
    """Class-balanced video-level BCE (validation loss): reals and fakes weigh 50/50, matching the training sampler."""
    y = df["label"].to_numpy().astype(float)
    z = df["logit"].to_numpy()
    per = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))      # numerically stable BCE with logits
    real, fake = y == 0, y == 1
    return float(0.5 * per[real].mean() + 0.5 * per[fake].mean())


def summarize(df: pd.DataFrame, threshold: float = 0.5) -> dict:
    out = {"threshold": float(threshold), "n_videos": int(len(df)),
           "overall": compute_all_metrics(df["label"], df["score"], threshold)}
    reals = df[df["label"] == 0]
    per = {}
    for m in METHODS:
        fakes = df[df["method"] == m]
        if len(fakes):
            sub = pd.concat([reals, fakes])
            per[m] = compute_all_metrics(sub["label"], sub["score"], threshold)
    out["per_method"] = per
    out["macro_mean"] = compute_mean_metrics(per)
    return out
