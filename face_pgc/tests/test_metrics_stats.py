import math

import numpy as np
import pandas as pd

from face_pgc.engine.early_stop import DivergenceGuard, EarlyStopper
from face_pgc.engine.evaluate import balanced_bce, summarize
from face_pgc.utils.metrics import compute_all_metrics, compute_auc, compute_eer, select_threshold
from face_pgc.utils.stats import bootstrap_ci, paired_bootstrap


def test_eer_perfect_and_hand_case():
    assert compute_eer(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 0.0
    # One real scored above one fake: with 2 v 2 the EER is 0.5 at the crossing.
    assert abs(compute_eer(np.array([0, 0, 1, 1]), np.array([0.1, 0.7, 0.6, 0.9])) - 0.5) < 1e-9


def test_metrics_and_threshold():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.55, 0.7, 0.8, 0.9, 0.95])
    m = compute_all_metrics(y, s, 0.5)
    assert m["real_acc"] == 2 / 3 and m["fake_acc"] == 1.0
    assert abs(m["f1"] - 2 * (5 / 6) * 1 / (5 / 6 + 1)) < 1e-9
    t = select_threshold(y, s)
    p = s >= t
    assert 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean()) >= 0.5 * (1 + 2 / 3) - 1e-9


def _df(n=60, seed=0, shift=1.0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    s = 1 / (1 + np.exp(-(rng.normal(size=n) + shift * (2 * y - 1))))
    return pd.DataFrame({"video_id": [f"v{i}" for i in range(n)], "label": y,
                         "pair_id": [f"p{i // 4}" for i in range(n)], "method": "Deepfakes", "score": s,
                         "logit": np.log(s / (1 - s))})


def test_bootstrap_ci_contains_estimate():
    df = _df()
    ci = bootstrap_ci(df, compute_auc, n_boot=300)
    assert ci["lo"] <= ci["estimate"] <= ci["hi"]


def test_paired_bootstrap_identical_models_zero_delta():
    df = _df()
    r = paired_bootstrap(df, df, compute_auc, n_boot=200)
    assert r["delta"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_balanced_bce_and_summary():
    df = _df()
    assert balanced_bce(df) > 0
    s = summarize(df, 0.5)
    assert "Deepfakes" in s["per_method"] and math.isfinite(s["overall"]["auc"])


def test_early_stopper_and_guard():
    es = EarlyStopper(patience=2, min_delta=0.0)
    for v in [1.0, 0.9, 0.95, 0.96]:
        es.step(v)
    assert es.should_stop and es.best == 0.9
    g = DivergenceGuard(factor=3.0, ema=0.5, warmup=3)
    assert not any(g.update(0.5) for _ in range(5))
    assert any(g.update(5.0) for _ in range(5))
    assert DivergenceGuard().update(float("nan"))
