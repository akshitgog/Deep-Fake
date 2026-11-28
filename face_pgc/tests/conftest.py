import copy
import os

import numpy as np
import pytest

from face_pgc.utils.config import load_config

TINY_DINO = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, mlp_ratio=2,
                 image_size=224, patch_size=14)


@pytest.fixture
def tiny_hf_config():
    from transformers import Dinov2Config

    return Dinov2Config(**TINY_DINO)


@pytest.fixture
def base_cfg():
    cfg = copy.deepcopy(load_config("base"))
    cfg["model"]["temporal"] = {"d_model": 32, "n_layers": 1, "n_heads": 4, "dropout": 0.0}
    cfg["model"]["lora_dropout"] = 0.0
    return cfg


@pytest.fixture
def tiny_dino_dir(tmp_path, tiny_hf_config):
    """A saved tiny DINOv2 under the name dinov2-small, so build_model() can load it like the real one."""
    from transformers import Dinov2Model

    root = tmp_path / "pretrained_dino"
    Dinov2Model(tiny_hf_config).save_pretrained(root / "dinov2-small")
    return str(root)


def make_rows(split, pairs, methods=("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")):
    rows = []
    for a, b in pairs:
        pid = f"{a}_{b}"
        for v in (a, b):
            rows.append(dict(video_id=f"original/{v}", split=split, label=0, method="original",
                             target_id=v, source_id=v, pair_id=pid, rel_path=f"original/{v}.mp4"))
        for m in methods:
            for t, s in ((a, b), (b, a)):
                rows.append(dict(video_id=f"{m}/{t}_{s}", split=split, label=1, method=m,
                                 target_id=t, source_id=s, pair_id=pid, rel_path=f"{m}/{t}_{s}.mp4"))
    return rows


def write_synthetic_cache(cache_dir, split, rows, n_frames=4, size=224, seed=0):
    """Fake cache where fakes have a bright square (an easy signal), for training smoke tests."""
    import csv
    import json

    from face_pgc.data.preprocess import INDEX_FIELDS

    os.makedirs(cache_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = np.lib.format.open_memmap(os.path.join(cache_dir, f"{split}.npy"), mode="w+", dtype=np.uint8,
                                    shape=(len(rows), n_frames, size, size, 3))
    for i, r in enumerate(rows):
        clip = rng.integers(40, 200, (n_frames, size, size, 3), dtype=np.uint8)
        if r["label"] == 1:
            clip[:, 20:80, 20:80] = 250
        arr[i] = clip
    arr.flush()
    with open(os.path.join(cache_dir, f"{split}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow(dict(cache_idx=i, video_id=r["video_id"], split=split, label=r["label"], method=r["method"],
                            target_id=r["target_id"], source_id=r["source_id"], pair_id=r["pair_id"],
                            n_frames=100, fps=30.0, frame_idx=json.dumps(list(range(n_frames))),
                            box=json.dumps([0, 0, size, size]), det_conf=json.dumps([1.0] * n_frames), det_ok=1))
