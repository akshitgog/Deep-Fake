# Derived from PGC/utils/metrics.py (Apache-2.0, see face_pgc/NOTICE).
# The PGC metrics are kept (acc, real_acc, fake_acc, AP, AUC; per-subset macro mean).
# Added: precision, recall, F1, balanced accuracy, EER, and choosing the threshold on validation.
from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

METRIC_NAMES = ["acc", "real_acc", "fake_acc", "balanced_acc", "precision", "recall", "f1", "ap", "auc", "eer"]


def _nan():
    return float("nan")


def compute_real_accuracy(y_true, y_pred):
    mask = y_true == 0
    return float((y_pred[mask] == 0).mean()) if mask.any() else _nan()


def compute_fake_accuracy(y_true, y_pred):
    mask = y_true == 1
    return float((y_pred[mask] == 1).mean()) if mask.any() else _nan()


def compute_average_precision(y_true, y_score):
    return float(average_precision_score(y_true, y_score)) if np.unique(y_true).size == 2 else _nan()


def compute_auc(y_true, y_score):
    if np.unique(y_true).size < 2:
        return _nan()
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return _nan()


def compute_eer(y_true, y_score):
    """Equal error rate: the point on the ROC curve where the false-positive and false-negative rates are equal (interpolated)."""
    if np.unique(y_true).size < 2:
        return _nan()
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    d = fpr - fnr                                   # increases from <= 0 to >= 0
    i = int(np.argmax(d >= 0))
    if i == 0 or d[i] == 0:
        return float((fpr[i] + fnr[i]) / 2)
    w = d[i] / (d[i] - d[i - 1])                    # linear interpolation between i - 1 and i
    return float(fpr[i] - w * (fpr[i] - fpr[i - 1]))


def select_threshold(y_true, y_score) -> float:
    """Pick the threshold that maximises balanced accuracy (applied to validation scores only)."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    if np.unique(y_true).size < 2:
        return 0.5
    cands = np.unique(y_score)
    best_t, best = 0.5, -1.0
    pos, neg = y_true == 1, y_true == 0
    for t in cands:
        pred = y_score >= t
        bacc = 0.5 * (pred[pos].mean() + (~pred[neg]).mean())
        if bacc > best:
            best, best_t = bacc, float(t)
    return best_t


def compute_all_metrics(y_true, y_score, threshold: float = 0.5) -> Dict[str, float]:
    y_true, y_score = np.asarray(y_true).astype(int), np.asarray(y_score, dtype=float)
    if y_true.size == 0:
        return {k: _nan() for k in METRIC_NAMES}
    y_pred = (y_score >= threshold).astype(np.int32)
    ra, fa = compute_real_accuracy(y_true, y_pred), compute_fake_accuracy(y_true, y_pred)
    both = np.unique(y_true).size == 2
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "real_acc": ra,
        "fake_acc": fa,
        "balanced_acc": float(np.nanmean([ra, fa])) if both else _nan(),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ap": compute_average_precision(y_true, y_score),
        "auc": compute_auc(y_true, y_score),
        "eer": compute_eer(y_true, y_score),
    }


def compute_mean_metrics(metrics_per_subset: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Macro mean across subsets (PGC convention)."""
    return {
        k: float(np.mean([m.get(k, _nan()) for m in metrics_per_subset.values()])) if metrics_per_subset else _nan()
        for k in METRIC_NAMES
    }


def format_metrics(m: Dict[str, float]) -> str:
    return " | ".join(f"{k}={m.get(k, _nan()):.4f}" for k in ("auc", "ap", "acc", "balanced_acc", "f1", "eer"))
