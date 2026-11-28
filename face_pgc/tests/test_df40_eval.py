"""CPU unit tests for the Experiment 2 DF40 OOD evaluator (evaluate_df40.py)."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from face_pgc.engine.checkpoint import save_checkpoint
from face_pgc.models import build_model
from face_pgc.scripts import evaluate_df40
from face_pgc.utils.metrics import METRIC_NAMES


def _write_img(path: str, val: int, ext: str = ".png", mode: str = "RGB", size=(256, 256)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.full((size[1], size[0], 3), val, dtype=np.uint8)
    img = Image.fromarray(arr)
    if mode != "RGB":
        img = img.convert(mode)
    if ext.lower() == ".gif":
        # Animated/palettized GIF (mode P) to match MidJourney edge case.
        img.convert("P").save(path, format="GIF")
    elif ext.lower() in (".jpg", ".jpeg"):
        img.save(path, format="JPEG")
    else:
        img.save(path)


def _write_df40_fixture(root):
    data_root = root / "df40"
    json_dir = root / "json"
    json_dir.mkdir(parents=True, exist_ok=True)

    # 1) Video dataset with unsorted numerical frames (>8 frames and <8 frames).
    simswap = {"simswap_Real": {"train": {}, "val": {}, "test": {}},
               "simswap_Fake": {"train": {}, "val": {}, "test": {}}}
    for idx, vid in enumerate(["00001", "00002"]):
        frames = [f"deepfakes_detection_datasets/Celeb-DF-v2/YouTube-real/frames/{vid}/{k:03d}.png"
                  for k in range(0, 120, 10)]  # 12 frames
        for fp in frames:
            _write_img(str(data_root / fp), val=60 + idx * 5)
        # Intentionally shuffle frame order like real DF40 JSONs.
        shuffled = list(reversed(frames))
        simswap["simswap_Real"]["test"][vid] = {"label": "simswap_Real", "frames": shuffled}
        simswap["simswap_Real"]["val"][vid] = {"label": "simswap_Real", "frames": shuffled}

    for idx, (vid, n_f) in enumerate([("id0_id1_0001", 10), ("id0_id1_0002", 3)]):
        frames = [f"deepfakes_detection_datasets/DF40/simswap/cdf/frames/{vid}/{k:03d}.png"
                  for k in range(n_f)]
        for fp in frames:
            _write_img(str(data_root / fp), val=210 + idx * 5)
        simswap["simswap_Fake"]["test"][vid] = {"label": "simswap_Fake", "frames": list(reversed(frames))}
        simswap["simswap_Fake"]["val"][vid] = {"label": "simswap_Fake", "frames": list(reversed(frames))}

    (json_dir / "simswap_cdf.json").write_text(json.dumps({"simswap_cdf": simswap}))

    # 2) Single-image EFS dataset mixing .jpg, .png, and palettized .gif.
    mj = {"MidJourney_Real": {"train": {}, "val": {}, "test": {}},
          "MidJourney_Fake": {"train": {}, "val": {}, "test": {}}}
    for k, ext in enumerate([".jpg", ".png"]):
        fp = f"deepfakes_detection_datasets/DF40/MidJourney/real/r{k}{ext}"
        _write_img(str(data_root / fp), val=70, ext=ext)
        mj["MidJourney_Real"]["test"][f"r{k}"] = {"label": "MidJourney_Real", "frames": [fp]}
    for k, ext in enumerate([".png", ".gif"]):
        fp = f"deepfakes_detection_datasets/DF40/MidJourney/fake/f{k}{ext}"
        _write_img(str(data_root / fp), val=220, ext=ext)
        mj["MidJourney_Fake"]["test"][f"f{k}"] = {"label": "MidJourney_Fake", "frames": [fp]}

    (json_dir / "MidJourney.json").write_text(json.dumps({"MidJourney": mj}))
    return str(data_root), str(json_dir)


def _save_run(tmp_path, base_cfg, tiny_dino_dir, pipeline: str, seed: int = 0, val_thr: float = 0.42):
    cfg = dict(base_cfg, name=pipeline, pipeline=pipeline, seed=seed)
    cfg["data"] = dict(base_cfg["data"], n_frames=8, image_size=224)
    cfg["model"] = dict(base_cfg["model"], dino_variant="dinov2-small", dino_pretrained_root=tiny_dino_dir)
    cfg["eval"] = dict(base_cfg["eval"], batch_size=2 if pipeline == "p4" else 4)
    cfg["resolved"] = {"precision": "fp32"}
    model = build_model(cfg)
    run_dir = tmp_path / "outputs" / pipeline / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg))
    save_checkpoint(str(run_dir / "best.pth"), model, tag="epoch0", val_auc=0.91)
    # Experiment 1 artifacts that evaluate_df40 must never overwrite.
    (run_dir / "TEST_DONE").write_text("keep")
    (run_dir / "test_metrics.json").write_text(json.dumps({"val_threshold": val_thr}))
    return run_dir


def test_frame_sorting_and_uniform_temporal_subsampling(tmp_path):
    data_root, json_dir = _write_df40_fixture(tmp_path)
    name, items = evaluate_df40.load_df40_items(os.path.join(json_dir, "simswap_cdf.json"), data_root)
    assert name == "simswap_cdf"
    assert len(items) == 4
    first_real = next(it for it in items if it["item_id"] == "00001")
    stems = [int(os.path.splitext(os.path.basename(p))[0]) for p in first_real["frames"]]
    assert stems == sorted(stems) and len(stems) == 12

    sub = evaluate_df40.select_temporal_frames(first_real["frames"], max_frames=8)
    sub_stems = [int(os.path.splitext(os.path.basename(p))[0]) for p in sub]
    assert len(sub_stems) == 8 and sub_stems == sorted(sub_stems)
    assert sub_stems[0] == stems[0] and sub_stems[-1] == stems[-1]

    short_fake = next(it for it in items if it["item_id"] == "id0_id1_0002")
    assert len(evaluate_df40.select_temporal_frames(short_fake["frames"], max_frames=8)) == 3


@pytest.mark.parametrize("pipeline", ["p1", "p2", "p3", "p3_mean", "p4"])
def test_evaluate_df40_all_pipelines_and_formats(tmp_path, base_cfg, tiny_dino_dir, pipeline):
    data_root, json_dir = _write_df40_fixture(tmp_path)
    run_dir = _save_run(tmp_path, base_cfg, tiny_dino_dir, pipeline=pipeline, seed=0, val_thr=0.42)

    res = evaluate_df40.evaluate_run(
        run_dir=str(run_dir),
        data_root=data_root,
        json_dir=json_dir,
        num_workers=0,
    )
    assert res["val_threshold"] == pytest.approx(0.42)
    assert (run_dir / "TEST_DONE").read_text() == "keep"
    assert json.loads((run_dir / "test_metrics.json").read_text()) == {"val_threshold": 0.42}

    df40_dir = run_dir / "df40"
    assert (df40_dir / "df40_metrics.json").is_file()
    for ds_name in ("simswap_cdf", "MidJourney"):
        csv_path = df40_dir / f"{ds_name}_scores.csv"
        assert csv_path.is_file()
        df = pd.read_csv(csv_path)
        assert list(df.columns) == ["item_id", "label", "label_name", "dataset",
                                    "n_frames_raw", "n_frames_eval", "logit", "score"]
        assert np.isfinite(df["score"]).all() and ((df["score"] >= 0.0) & (df["score"] <= 1.0)).all()
        ds_m = res["datasets"][ds_name]
        for key in ("at_val_threshold", "at_0.5"):
            assert set(ds_m[key].keys()) == set(METRIC_NAMES)
            assert np.isfinite(ds_m[key]["auc"])

    if pipeline == "p4":
        assert res["datasets"]["simswap_cdf"]["frames_per_item"]["max"] == 8
        assert res["datasets"]["simswap_cdf"]["frames_per_item"]["min"] == 3
        assert res["datasets"]["MidJourney"]["frames_per_item"]["max"] == 1
        assert res["datasets"]["MidJourney"]["frames_per_item"]["min"] == 1
    else:
        assert res["datasets"]["simswap_cdf"]["frames_per_item"]["max"] == 12
        assert res["datasets"]["simswap_cdf"]["frames_per_item"]["min"] == 3


def test_dedup_matches_uncached_and_multi_run_report(tmp_path, base_cfg, tiny_dino_dir):
    data_root, json_dir = _write_df40_fixture(tmp_path)
    # Create a second CDF JSON sharing the exact same real items.
    with open(os.path.join(json_dir, "simswap_cdf.json")) as f:
        s_json = json.load(f)["simswap_cdf"]
    inswap = {"inswap_Real": s_json["simswap_Real"], "inswap_Fake": s_json["simswap_Fake"]}
    (tmp_path / "json" / "inswap_cdf.json").write_text(json.dumps({"inswap_cdf": inswap}))

    run0 = _save_run(tmp_path, base_cfg, tiny_dino_dir, pipeline="p3", seed=0, val_thr=0.51)
    run1 = _save_run(tmp_path, base_cfg, tiny_dino_dir, pipeline="p3", seed=1, val_thr=0.49)

    evaluate_df40.evaluate_run(str(run0), data_root=data_root, json_dir=json_dir, num_workers=0,
                               dedup=True)
    uncached_dir = tmp_path / "uncached_df40"
    evaluate_df40.evaluate_run(str(run0), data_root=data_root, json_dir=json_dir, out_dir=str(uncached_dir),
                               num_workers=0, dedup=False)
    df_dedup = pd.read_csv(run0 / "df40" / "inswap_cdf_scores.csv")
    df_nodedup = pd.read_csv(uncached_dir / "inswap_cdf_scores.csv")
    np.testing.assert_allclose(df_dedup["logit"].to_numpy(), df_nodedup["logit"].to_numpy(), atol=1e-6)

    evaluate_df40.evaluate_run(str(run1), data_root=data_root, json_dir=json_dir, num_workers=0)
    rep_dir = tmp_path / "outputs" / "df40_report"
    rep = evaluate_df40.summarize_df40_runs(str(tmp_path / "outputs"), str(rep_dir))
    assert rep["pipelines"]["p3"]["seeds"] == [0, 1]
    assert "FS" in rep["pipelines"]["p3"]["family_auc_summary"]
    assert (rep_dir / "df40_report.md").is_file() and (rep_dir / "df40_report.json").is_file()


def test_skips_zero_byte_images_cleanly(tmp_path, base_cfg, tiny_dino_dir):
    data_root, json_dir = _write_df40_fixture(tmp_path)
    # Add one 0-byte single-image item in MidJourney (mimicking official DF40 MidJourney.zip bug).
    mj_path = os.path.join(json_dir, "MidJourney.json")
    mj = json.loads(open(mj_path).read())
    bad_rel = "deepfakes_detection_datasets/DF40/MidJourney/fake/bad_empty.png"
    open(os.path.join(data_root, bad_rel), "wb").close()
    mj["MidJourney"]["MidJourney_Fake"]["test"]["bad_empty"] = {"label": "MidJourney_Fake", "frames": [bad_rel]}
    open(mj_path, "w").write(json.dumps(mj))

    run_dir = _save_run(tmp_path, base_cfg, tiny_dino_dir, pipeline="p1", seed=0, val_thr=0.5)
    res = evaluate_df40.evaluate_run(str(run_dir), data_root=data_root, json_dir=json_dir,
                                     datasets=["MidJourney"], num_workers=0)
    assert res["datasets"]["MidJourney"]["n_items"] == 4
    assert res["datasets"]["MidJourney"]["skipped_unreadable_frames"] == 1
    assert res["datasets"]["MidJourney"]["skipped_unreadable_items"] == 1
