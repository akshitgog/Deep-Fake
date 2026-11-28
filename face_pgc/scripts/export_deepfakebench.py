"""Export our exact crops and splits for DeepfakeBench (Xception, FTCN), so the baselines see the same
videos, frames and faces as P1–P4.

    python -m face_pgc.scripts.export_deepfakebench --cache ../data/cache/c23 --out ../data/deepfakebench

Writes PNG frames to <out>/FaceForensics++/<label>/<split>/<video>/<k>.png and dataset JSON in the layout
DeepfakeBench's preprocessing/rearrange.py produces:
    {"FaceForensics++": {label: {split: {"c23": {video: {"label": label, "frames": [...]}}}}}}
with labels FF-real, FF-DF, FF-F2F, FF-FS, FF-NT.

CHECK BEFORE TRAINING: DeepfakeBench's config paths (dataset_json_folder, rgb_dir) and the exact JSON
layout its loader expects were only partly confirmed. Compare with a JSON that rearrange.py produces,
and adjust this script if they differ. Also note:
  * DeepfakeBench's Xception config uses 256x256 inputs and 32 frames/video; ours has 8 frames at 224.
    Set frame_num to 8 and either resolution 224 or let it resize; report what you used.
  * FTCN uses 16-frame clips (clip_size 16). With 8 frames, set clip_size 8, or re-export 16 frames
    for FTCN only (preprocess with --n-frames 16), and say which in the results.
"""
import argparse
import json
import os
import sys

from PIL import Image

from ..data.cache import ClipCache

LABELS = {"original": "FF-real", "Deepfakes": "FF-DF", "Face2Face": "FF-F2F", "FaceSwap": "FF-FS",
          "NeuralTextures": "FF-NT"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    args = ap.parse_args(argv)

    root = os.path.join(args.out, "FaceForensics++")
    data = {}
    for split in args.splits:
        cache = ClipCache(args.cache, split)
        for i, r in enumerate(cache.rows):
            label = LABELS[r["method"]]
            name = r["video_id"].split("/")[-1]
            vdir = os.path.join(root, label, split, name)
            os.makedirs(vdir, exist_ok=True)
            frames = []
            for k, frame in enumerate(cache.clip(i)):
                p = os.path.join(vdir, f"{k:03d}.png")
                if not os.path.isfile(p):
                    Image.fromarray(frame).save(p)
                frames.append(os.path.abspath(p))
            data.setdefault(label, {}).setdefault(split, {}).setdefault(args.compression, {})[name] = {
                "label": label, "frames": frames}
        print(f"{split}: exported {len(cache)} videos")
    js_dir = os.path.join(args.out, "dataset_json")
    os.makedirs(js_dir, exist_ok=True)
    with open(os.path.join(js_dir, "FaceForensics++.json"), "w") as f:
        json.dump({"FaceForensics++": data}, f)
    print("JSON:", os.path.join(js_dir, "FaceForensics++.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
