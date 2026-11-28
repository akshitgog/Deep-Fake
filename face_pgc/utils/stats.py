"""Cluster bootstrap (by FF++ pair), paired comparisons between models, and aggregation across seeds."""
from typing import Callable, Dict, List

import numpy as np
import pandas as pd


def _clusters(df: pd.DataFrame, cluster_col: str):
    groups = df.groupby(cluster_col).indices
    keys = list(groups)
    return keys, [groups[k] for k in keys]


def bootstrap_ci(df: pd.DataFrame, metric: Callable[[np.ndarray, np.ndarray], float],
                 n_boot: int = 2000, seed: int = 0, cluster_col: str = "pair_id", alpha: float = 0.05) -> Dict:
    """95% CI for metric(labels, scores), resampling whole pairs so related videos move together."""
    rng = np.random.default_rng(seed)
    y, s = df["label"].to_numpy(), df["score"].to_numpy()
    _, idx = _clusters(df, cluster_col)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        sel = np.concatenate([idx[i] for i in pick])
        if np.unique(y[sel]).size < 2:
            continue
        vals.append(metric(y[sel], s[sel]))
    vals = np.asarray(vals)
    return {"estimate": float(metric(y, s)), "lo": float(np.quantile(vals, alpha / 2)),
            "hi": float(np.quantile(vals, 1 - alpha / 2)), "n_boot": int(len(vals))}


def paired_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, metric: Callable,
                     n_boot: int = 2000, seed: int = 0, cluster_col: str = "pair_id", alpha: float = 0.05) -> Dict:
    """Delta = metric(B) - metric(A) on the same test videos, using the same resampled pairs for both models."""
    m = df_a[["video_id", "label", cluster_col, "score"]].merge(
        df_b[["video_id", "score"]], on="video_id", suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(df_a) or len(m) != len(df_b):
        raise ValueError("The two score files do not cover the same videos")
    rng = np.random.default_rng(seed)
    y, sa, sb = m["label"].to_numpy(), m["score_a"].to_numpy(), m["score_b"].to_numpy()
    _, idx = _clusters(m, cluster_col)
    deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        sel = np.concatenate([idx[i] for i in pick])
        if np.unique(y[sel]).size < 2:
            continue
        deltas.append(metric(y[sel], sb[sel]) - metric(y[sel], sa[sel]))
    deltas = np.asarray(deltas)
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {"delta": float(metric(y, sb) - metric(y, sa)), "lo": float(np.quantile(deltas, alpha / 2)),
            "hi": float(np.quantile(deltas, 1 - alpha / 2)), "p_two_sided": float(min(1.0, p))}


def seed_summary(values: List[float]) -> Dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}
