"""Tests for the review fixes: download filename collisions, reuse-cache settings check, several reuse caches."""
import json
import os
import threading
import time
import types
import zipfile

import numpy as np
import pytest

from face_pgc.data.cache import ClipCache
from face_pgc.scripts import download_subset, preprocess_ffpp
from face_pgc.tests.conftest import write_synthetic_cache


def _fake_kaggle(zipped=False, delay=0.2):
    """Stand-in for `kaggle datasets download -f <rel> -p <dir>`: saves the file under its BARE filename
    in <dir> (like the real CLI), optionally zipped, and waits so parallel calls overlap."""
    def run(cmd, capture_output=True, text=True):
        rel = cmd[cmd.index("-f") + 1]
        out_dir = cmd[cmd.index("-p") + 1]
        name = os.path.basename(rel)
        time.sleep(delay)
        if zipped:
            with zipfile.ZipFile(os.path.join(out_dir, name + ".zip"), "w") as zf:
                zf.writestr(name, rel)
        else:
            with open(os.path.join(out_dir, name), "w") as f:
                f.write(rel)                                   # content = which video this really is
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    return run


@pytest.mark.parametrize("zipped", [False, True])
def test_parallel_downloads_with_same_filename_do_not_collide(tmp_path, monkeypatch, zipped):
    monkeypatch.setattr(download_subset.subprocess, "run", _fake_kaggle(zipped=zipped))
    monkeypatch.setattr(download_subset, "video_ok", lambda p: (True, "avc1"))
    rels = [f"FF++/{m}/001_870.mp4" for m in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")]
    threads = [threading.Thread(target=download_subset.download_one, args=("x/y", r, str(tmp_path)))
               for r in rels]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in rels:
        with open(tmp_path / r) as f:
            assert f.read() == r                               # each method kept its own video
    assert not os.listdir(tmp_path / ".download_tmp")          # temp folders cleaned up
    assert not (tmp_path / "001_870.mp4").exists()


def _meta(cache_dir, **over):
    meta = dict(n_frames=4, stride=3, size=64, scale=1.3, min_conf=0.9)
    meta.update(over)
    with open(os.path.join(cache_dir, "cache_meta.json"), "w") as f:
        json.dump(meta, f)


def _args(**over):
    a = dict(n_frames=4, stride=3, size=64, scale=1.3, min_conf=0.9)
    a.update(over)
    return types.SimpleNamespace(**a)


def test_reuse_settings_must_match(tmp_path):
    d = tmp_path / "old"
    d.mkdir()
    with pytest.raises(SystemExit, match="no cache_meta.json"):
        preprocess_ffpp.check_reuse_settings(str(d), _args())
    _meta(str(d), stride=2)
    with pytest.raises(SystemExit, match="stride"):
        preprocess_ffpp.check_reuse_settings(str(d), _args())
    _meta(str(d))
    preprocess_ffpp.check_reuse_settings(str(d), _args())      # identical settings: accepted


def _row(vid):
    return dict(video_id=f"original/{vid}", split="train", label=0, method="original", target_id=vid,
                source_id=vid, pair_id="000_001", rel_path=f"original/{vid}.mp4")


def test_clips_reused_from_several_caches(tmp_path):
    from face_pgc.data.preprocess import process_split

    a, b = tmp_path / "cache_a", tmp_path / "cache_b"
    write_synthetic_cache(str(a), "train", [_row("000")], n_frames=4, size=64, seed=1)
    write_synthetic_cache(str(b), "train", [_row("001")], n_frames=4, size=64, seed=2)
    ca, cb = ClipCache(str(a), "train"), ClipCache(str(b), "train")
    out = tmp_path / "cache_new"
    # No raw videos exist: every clip must come from one of the two caches.
    process_split([_row("000"), _row("001")], str(tmp_path / "raw"), str(out), "train",
                  n_frames=4, size=64, reuse_clips=[ca, cb])
    new = ClipCache(str(out), "train")
    assert np.array_equal(new.clip(0), ca.clip(0)) and np.array_equal(new.clip(1), cb.clip(0))


def test_preprocess_cli_accepts_several_reuse_dirs(tmp_path):
    import csv

    from face_pgc.data.ffpp_index import MANIFEST_FIELDS

    a, b = tmp_path / "cache_a", tmp_path / "cache_b"
    write_synthetic_cache(str(a), "train", [_row("000")], n_frames=4, size=64, seed=1)
    write_synthetic_cache(str(b), "train", [_row("001")], n_frames=4, size=64, seed=2)
    _meta(str(a))
    _meta(str(b))
    manifest = tmp_path / "m.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows([_row("000"), _row("001")])
    common = ["--manifest", str(manifest), "--raw-root", str(tmp_path / "raw"), "--splits", "train",
              "--n-frames", "4", "--size", "64"]
    assert preprocess_ffpp.main(common + ["--out", str(tmp_path / "new"),
                                          "--reuse-clips-from", str(a), str(b)]) == 0
    assert len(ClipCache(str(tmp_path / "new"), "train")) == 2
    _meta(str(b), scale=1.5)
    with pytest.raises(SystemExit, match="scale"):
        preprocess_ffpp.main(common + ["--out", str(tmp_path / "new2"), "--reuse-clips-from", str(a), str(b)])
