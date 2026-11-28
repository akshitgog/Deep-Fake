import os
from collections import Counter

import numpy as np
import pytest
import torch

from face_pgc.data.cache import ClipCache
from face_pgc.data.datasets import ClipDataset, FrameDataset
from face_pgc.data.ffpp_index import (build_manifest, check_no_leakage, classify_path, index_files,
                                      select_pairs)
from face_pgc.data.preprocess import clip_box, crop_resize, sample_frame_indices, track_face
from face_pgc.data.samplers import balanced_weights, make_balanced_sampler
from face_pgc.tests.conftest import make_rows, write_synthetic_cache

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def fake_mirror(pairs, layout="official"):
    paths = []
    for a, b in pairs:
        for v in (a, b):
            paths.append(f"original_sequences/youtube/c23/videos/{v}.mp4" if layout == "official"
                         else f"FF++/original/{v}.mp4")
        for m in METHODS:
            for t, s in ((a, b), (b, a)):
                paths.append(f"manipulated_sequences/{m}/c23/videos/{t}_{s}.mp4" if layout == "official"
                             else f"FF++/{m}/{t}_{s}.mp4")
    return paths


def test_classify_path_layouts():
    assert classify_path("manipulated_sequences/Deepfakes/c23/videos/000_003.mp4") == \
        dict(method="Deepfakes", target_id="000", source_id="003", compression="c23")
    assert classify_path("original_sequences/youtube/c40/videos/123.mp4")["method"] == "original"
    assert classify_path("FaceForensics++_C23/face2face/001_870.mp4")["method"] == "Face2Face"
    assert classify_path("manipulated_sequences/FaceShifter/c23/videos/000_003.mp4") is None
    assert classify_path("original_sequences/actors/c23/videos/01__walk.mp4") is None


def test_index_filters_compression():
    paths = fake_mirror([("000", "003")]) + [p.replace("c23", "c40") for p in fake_mirror([("000", "003")])]
    idx = index_files(paths, "c23")
    assert len(idx) == 10 and all("c23" in p for p in idx.values())


def _splits():
    ids = [f"{i:03d}" for i in range(1000)]
    pairs = [(ids[2 * i], ids[2 * i + 1]) for i in range(500)]
    return {"train": pairs[:360], "val": pairs[360:430], "test": pairs[430:500]}


def test_manifest_counts_and_no_leakage():
    splits = _splits()
    all_pairs = splits["train"] + splits["val"] + splits["test"]
    index = index_files(fake_mirror(all_pairs, layout="flat"), "c23")
    rows = build_manifest(index, splits, {"train": 0.25, "val": 1.0, "test": 1.0}, seed=0)
    c = Counter(r["split"] for r in rows)
    assert c == {"train": 900, "val": 700, "test": 700}
    tr = [r for r in rows if r["split"] == "train"]
    assert Counter(r["label"] for r in tr) == {0: 180, 1: 720}
    check_no_leakage(rows)


def test_leakage_is_detected():
    rows = make_rows("train", [("000", "001")]) + make_rows("test", [("001", "002")])
    with pytest.raises(AssertionError):
        check_no_leakage(rows)


def test_missing_videos_fail_loudly():
    splits = _splits()
    index = index_files(fake_mirror(splits["val"][:1], layout="flat"), "c23")
    with pytest.raises(ValueError):
        build_manifest(index, splits, {"train": 0.2, "val": 1.0, "test": 1.0}, seed=0)


def test_sanity_subset_is_prefix_of_main_subset():
    pairs = _splits()["train"]
    s10 = set(select_pairs(pairs, 0.1, 0))
    s20 = set(select_pairs(pairs, 0.2, 0))
    s25 = set(select_pairs(pairs, 0.25, 0))
    s50 = set(select_pairs(pairs, 0.5, 0))
    s100 = set(select_pairs(pairs, 1.0, 0))
    assert s10 <= s20 <= s25 <= s50 <= s100


def test_frame_sampling_and_boxes():
    assert sample_frame_indices(300, 8, 3) == [139 + 3 * k for k in range(8)]
    assert sample_frame_indices(5, 8, 3)[-1] == 4
    b = clip_box(np.array([[10, 20, 110, 140], [12, 22, 112, 142]], float), 640, 480, 1.3)
    assert b[2] - b[0] == b[3] - b[1] == 156
    crop = crop_resize(np.full((100, 100, 3), 255, np.uint8), [-50, -50, 50, 50], 64)
    assert crop.shape == (64, 64, 3) and crop[0, 0].sum() == 0 and crop[-1, -1].sum() == 765


def test_track_face_follows_same_person():
    a, b = np.array([0, 0, 50, 50.]), np.array([200, 200, 300, 300.])
    per = [(np.stack([a, b]), np.array([0.99, 0.99])),
           (np.stack([b + 5, a + 2]), np.array([0.99, 0.99])),
           (None, None)]
    boxes, confs = track_face(per, 0.9)
    assert np.allclose(boxes[0], b) and np.allclose(boxes[1], b + 5) and confs[2] == 0


def test_balanced_sampler():
    labels = [0] * 10 + [1] * 40
    methods = ["original"] * 10 + [m for m in METHODS for _ in range(10)]
    w = balanced_weights(labels, methods)
    assert abs(w[:10].sum().item() - 0.5) < 1e-9
    assert all(abs(w[10 + 10 * k: 20 + 10 * k].sum().item() - 0.125) < 1e-9 for k in range(4))


def test_cache_and_datasets(tmp_path):
    rows = make_rows("train", [("000", "001")])
    write_synthetic_cache(str(tmp_path), "train", rows, n_frames=4)
    cache = ClipCache(str(tmp_path), "train")
    fd = FrameDataset(cache, train=True)
    s = fd[5]
    assert len(fd) == 40 and s["image"].shape == (6, 224, 224) and s["video_idx"] == 1
    cd = ClipDataset(cache, train=True)
    c = cd[3]
    assert c["image"].shape == (4, 6, 224, 224)
    # The same flip/jitter draw on every frame: the injected square stays in the same place.
    sampler = make_balanced_sampler(fd, seed=0, epoch=0)
    picks = list(sampler)
    assert picks == list(make_balanced_sampler(fd, seed=0, epoch=0))
    frac_real = np.mean([cache.rows[i // 4]["label"] == 0 for i in picks])
    assert 0.25 < frac_real < 0.75


def test_preprocess_split_on_real_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from face_pgc.data.preprocess import process_split

    raw = tmp_path / "raw" / "original"
    raw.mkdir(parents=True)
    path = raw / "000.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for i in range(40):
        w.write(np.full((240, 320, 3), i * 5, np.uint8))
    w.release()
    rows = [dict(video_id="original/000", split="test", label=0, method="original", target_id="000",
                 source_id="000", pair_id="000_001", rel_path="original/000.mp4")]
    reuse = {"original/000": {"frame_idx": [10, 13, 16, 19], "box": [100, 60, 220, 180],
                              "det_conf": [1, 1, 1, 1], "det_ok": 1}}
    out = tmp_path / "cache"
    process_split(rows, str(tmp_path / "raw"), str(out), "test", n_frames=4, size=64, reuse=reuse)
    cache = ClipCache(str(out), "test")
    assert cache.array.shape == (1, 4, 64, 64, 3) and cache.rows[0]["frame_idx"] == [10, 13, 16, 19]
    assert cache.array[0, 3].mean() > cache.array[0, 0].mean()          # frames are in order


def test_preprocess_parallel_matches_serial(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from face_pgc.data.preprocess import process_split

    raw = tmp_path / "raw" / "original"
    raw.mkdir(parents=True)
    rows, reuse = [], {}
    for vid in ("000", "001", "002"):
        w = cv2.VideoWriter(str(raw / f"{vid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
        for i in range(25):
            w.write(np.full((120, 160, 3), (int(vid) + 1) * 30 + i * 3, np.uint8))
        w.release()
        key = f"original/{vid}"
        rows.append(dict(video_id=key, split="test", label=0, method="original", target_id=vid,
                         source_id=vid, pair_id="000_001", rel_path=f"original/{vid}.mp4"))
        reuse[key] = {"frame_idx": [4, 7, 10, 13], "box": [20, 10, 120, 110], "det_conf": [1, 1, 1, 1], "det_ok": 1}

    process_split(rows, str(tmp_path / "raw"), str(tmp_path / "c1"), "test", n_frames=4, size=64, reuse=reuse, workers=1)
    process_split(rows, str(tmp_path / "raw"), str(tmp_path / "c2"), "test", n_frames=4, size=64, reuse=reuse, workers=2)
    c1, c2 = ClipCache(str(tmp_path / "c1"), "test"), ClipCache(str(tmp_path / "c2"), "test")
    assert np.array_equal(c1.array, c2.array)
    assert [r["frame_idx"] for r in c1.rows] == [r["frame_idx"] for r in c2.rows]


def test_reuse_clips_from_avoids_reprocessing(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from face_pgc.data.preprocess import process_split

    old_rows = [dict(video_id="original/000", split="train", label=0, method="original", target_id="000",
                     source_id="000", pair_id="000_001", rel_path="original/000.mp4")]
    old_cache_dir = tmp_path / "cache_25"
    write_synthetic_cache(str(old_cache_dir), "train", old_rows, n_frames=4, size=64, seed=7)
    old_cache = ClipCache(str(old_cache_dir), "train")

    # Add a new video while keeping original/000 without its raw mp4 on disk.
    raw = tmp_path / "raw" / "original"
    raw.mkdir(parents=True)
    w = cv2.VideoWriter(str(raw / "001.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (128, 128))
    for i in range(20):
        w.write(np.full((128, 128, 3), 100 + i * 5, np.uint8))
    w.release()

    new_rows = old_rows + [dict(video_id="original/001", split="train", label=0, method="original", target_id="001",
                                source_id="001", pair_id="000_001", rel_path="original/001.mp4")]
    new_cache_dir = tmp_path / "cache_50"
    process_split(new_rows, str(tmp_path / "raw"), str(new_cache_dir), "train", n_frames=4, size=64,
                  reuse={"original/001": {"frame_idx": [0, 3, 6, 9], "box": [16, 16, 112, 112],
                                          "det_conf": [1, 1, 1, 1], "det_ok": 1}},
                  reuse_clips=old_cache)
    new_cache = ClipCache(str(new_cache_dir), "train")
    assert len(new_cache) == 2
    assert np.array_equal(new_cache.clip(0), old_cache.clip(0))


def test_verify_ffpp_defaults_to_25pct_and_download_skips_cached(tmp_path):
    from face_pgc.scripts import download_subset, verify_ffpp

    splits = _splits()
    raw = tmp_path / "mirror"
    for p in fake_mirror(splits["train"] + splits["val"] + splits["test"], layout="flat"):
        f = raw / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"")
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    import json
    for sp, pairs in splits.items():
        (splits_dir / f"{sp}.json").write_text(json.dumps(pairs))

    manifest = tmp_path / "manifest.csv"
    assert verify_ffpp.main(["--local-root", str(raw), "--assume-compression",
                             "--splits-dir", str(splits_dir), "--out", str(manifest)]) == 0
    summary = json.loads((tmp_path / "manifest_summary.json").read_text())
    assert summary["counts"]["train"]["original"] == 180  # 25% of 360 pairs = 90 pairs = 180 originals

    # If all manifest videos are already in --reuse-cache, download_subset skips everything (0 fetches).
    from face_pgc.data.ffpp_index import read_manifest
    cache_dir = tmp_path / "existing_cache"
    write_synthetic_cache(str(cache_dir), "train", read_manifest(str(manifest))[:2], n_frames=2, size=32)
    subset_manifest = tmp_path / "small_manifest.csv"
    import csv
    with open(manifest, newline="") as src_f, open(subset_manifest, "w", newline="") as dst_f:
        r = list(csv.DictReader(src_f))
        w = csv.DictWriter(dst_f, fieldnames=r[0].keys())
        w.writeheader()
        w.writerows(r[:2])
    assert download_subset.main(["--manifest", str(subset_manifest), "--raw-root", str(tmp_path / "dl"),
                                 "--reuse-cache", str(cache_dir), "--dataset", "unused/unused"]) == 0
