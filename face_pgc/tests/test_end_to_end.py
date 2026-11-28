"""Whole pipeline on CPU with a tiny DINOv2 and a synthetic cache: train -> resume -> evaluate -> report."""
import json
import os

import pytest
import torch

from face_pgc.engine.trainer import FacePGCTrainer
from face_pgc.models import build_model
from face_pgc.scripts import evaluate as eval_script
from face_pgc.scripts import report as report_script
from face_pgc.scripts import subset_cache
from face_pgc.scripts import train as train_script
from face_pgc.tests.conftest import make_rows, write_synthetic_cache
from face_pgc.utils.config import load_config


def test_scheduler_counts_optimizer_steps(base_cfg, tiny_hf_config):
    cfg = dict(base_cfg, pipeline="p1")
    model = build_model(cfg, hf_config=tiny_hf_config)
    tr = FacePGCTrainer(cfg, model, torch.device("cpu"), "fp32", accumulation_steps=3)
    tr.setup_scheduler(total_optimizer_steps=4, warmup_frac=0.0, eta_min_frac=0.01)
    batch = {"image": torch.randn(2, 6, 224, 224), "label": torch.tensor([0, 1])}
    tr.train()
    for _ in range(10):                         # 10 batches, accumulation 3 -> 3 full steps + 1 at finalize
        tr.set_input(batch)
        tr.optimize_parameters()
    tr.finalize_epoch()
    assert tr.optimizer_steps == 4 and tr.current_step == 0
    assert abs(tr.optimizer.param_groups[0]["lr"] - 5e-5 * 0.01) < 1e-12     # schedule ends exactly at eta_min


def test_overfits_one_batch(base_cfg, tiny_hf_config):
    torch.manual_seed(0)
    cfg = dict(base_cfg, pipeline="p3")
    cfg["train"] = dict(base_cfg["train"], lr=3e-3, label_smoothing=0.0)
    model = build_model(cfg, hf_config=tiny_hf_config)
    tr = FacePGCTrainer(cfg, model, torch.device("cpu"), "fp32", accumulation_steps=1)
    batch = {"image": torch.randn(4, 6, 224, 224), "label": torch.tensor([0, 1, 0, 1])}
    tr.train()
    losses = []
    for _ in range(40):
        tr.set_input(batch)
        losses.append(tr.optimize_parameters())
    assert losses[-1] < 0.25 * losses[0]


@pytest.fixture
def workspace(tmp_path, tiny_dino_dir):
    rows = {"train": make_rows("train", [("000", "001"), ("002", "003")]),
            "val": make_rows("val", [("010", "011"), ("012", "013")]),
            "test": make_rows("test", [("020", "021"), ("022", "023")])}
    cache = tmp_path / "cache"
    for split, r in rows.items():
        write_synthetic_cache(str(cache), split, r, n_frames=4, seed=hash(split) % 100)
    return tmp_path, str(cache), tiny_dino_dir


def _sets(tmp_path, cache, dino, pipeline, epochs=2):
    return [f"pipeline={pipeline}", f"name={pipeline}", f"paths.cache_dir={cache}",
            f"paths.c40_cache_dir={cache}", f"paths.outputs={tmp_path / 'outputs'}",
            "data.n_frames=4", "data.num_workers=0", "model.dino_variant=dinov2-small",
            f"model.dino_pretrained_root={dino}", "model.lora_dropout=0.0",
            "model.temporal={d_model: 32, n_layers: 1, n_heads: 4, dropout: 0.0}",
            f"train.max_epochs={epochs}", "train.micro_batch=4" if pipeline != "p4" else "train.micro_batch=2",
            "train.effective_batch_frames=8", "train.lr=1e-3", "eval.batch_size=8"]


@pytest.mark.parametrize("pipeline", ["p1", "p3", "p4"])
def test_train_resume_evaluate(workspace, pipeline):
    tmp_path, cache, dino = workspace
    sets = _sets(tmp_path, cache, dino, pipeline, epochs=1)
    assert train_script.main(["--config", "base", "--seed", "0", "--set", *sets]) == 0
    run_dir = tmp_path / "outputs" / pipeline / "seed0"
    assert json.loads((run_dir / "STATUS").read_text())["status"] == "done"
    for f in ("best.pth", "last.pth", "timing.json", "val_scores_epoch0.csv", "config.json"):
        assert (run_dir / f).is_file(), f
    assert os.path.getsize(run_dir / "best.pth") < 5e6           # trainable weights only

    # Resume: raise max_epochs to 2 and run again -> continues at epoch 1 instead of restarting.
    sets2 = _sets(tmp_path, cache, dino, pipeline, epochs=2)
    assert train_script.main(["--config", "base", "--seed", "0", "--set", *sets2]) == 0
    log = (run_dir / "train.log").read_text()
    assert "Resumed from" in log and (run_dir / "val_scores_epoch1.csv").is_file()

    assert eval_script.main(["--run-dir", str(run_dir), "--c40", "--num-workers", "0"]) == 0
    m = json.loads((run_dir / "test_metrics.json").read_text())
    assert 0.0 <= m["test"]["at_val_threshold"]["overall"]["auc"] <= 1.0
    assert (run_dir / "TEST_DONE").is_file()


def test_report_and_subset(workspace, tmp_path):
    tmp_path, cache, dino = workspace
    for p in ("p1", "p2"):
        assert train_script.main(["--config", "base", "--seed", "0", "--set", *_sets(tmp_path, cache, dino, p, 1)]) == 0
        assert eval_script.main(["--run-dir", str(tmp_path / "outputs" / p / "seed0"), "--num-workers", "0"]) == 0
    out = tmp_path / "report"
    assert report_script.main(["--outputs", str(tmp_path / "outputs"), "--out", str(out), "--n-boot", "50"]) == 0
    md = (out / "report_test.md").read_text(encoding="utf-8")
    assert "Δres" in md and "| p1 |" in md
    assert subset_cache.main(["--src", cache, "--dst", str(tmp_path / "small"), "--fraction", "0.5"]) == 0
    from face_pgc.data.cache import ClipCache

    assert len(ClipCache(str(tmp_path / "small"), "train")) == 10


def test_drive_env_config_and_init_from(workspace, tmp_path, monkeypatch):
    _, cache, dino = workspace
    monkeypatch.setenv("FACE_PGC_DRIVE", "/teamspace/uploads/face_pgc")
    cfg = load_config("base")
    assert cfg["paths"]["outputs"] == "/teamspace/uploads/face_pgc/outputs"
    assert cfg["paths"]["cache_dir"] == "/teamspace/uploads/face_pgc/data/cache/c23"
    monkeypatch.setenv("FACE_PGC_CACHE", "/tmp/local_cache/c23")
    cfg2 = load_config("base")
    assert cfg2["paths"]["cache_dir"] == "/tmp/local_cache/c23"
    assert cfg2["paths"]["outputs"] == "/teamspace/uploads/face_pgc/outputs"

    # Train 1 epoch, then warm-start a new output directory with --init-from.
    sets = _sets(tmp_path, cache, dino, "p1", epochs=1)
    assert train_script.main(["--config", "base", "--seed", "0", "--set", *sets]) == 0
    best = tmp_path / "outputs" / "p1" / "seed0" / "best.pth"
    sets_next = [s if not s.startswith("paths.outputs=") else f"paths.outputs={tmp_path / 'outputs_50'}" for s in sets]
    assert train_script.main(["--config", "base", "--seed", "0", "--init-from", str(best), "--set", *sets_next]) == 0
    next_dir = tmp_path / "outputs_50" / "p1" / "seed0"
    assert "Initialized trainable weights from" in (next_dir / "train.log").read_text()
