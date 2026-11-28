"""Peak-patch maps (P3-type runs) and temporal attention (P4) for a few test videos.

    python -m face_pgc.scripts.visualize --run-dir ../outputs/p3/seed0 --n-per-method 2

For each chosen video (first frame): the face crop, the RGB score map (16x16 patch grid) and the residual
score map (28x28) overlaid, with boxes around the top-k RGB patches, like the paper's Fig. 10/11.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..data.cache import ClipCache
from ..data.ffpp_index import METHODS, ORIGINAL
from ..data.transforms import ClipEvalTransform, create_eval_transforms
from ..engine.checkpoint import load_checkpoint, load_trainable_state_dict
from ..models import build_model, is_temporal


def heat(base: np.ndarray, scores: np.ndarray, alpha=0.45) -> Image.Image:
    s = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    hm = np.array(Image.fromarray((s * 255).astype(np.uint8)).resize(base.shape[1::-1], Image.BILINEAR)) / 255.0
    color = np.stack([hm, np.zeros_like(hm), 1 - hm], axis=-1) * 255          # red = high score
    return Image.fromarray((base * (1 - alpha) + color * alpha).astype(np.uint8))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--n-per-method", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=4)
    args = ap.parse_args(argv)
    with open(os.path.join(args.run_dir, "config.json")) as f:
        cfg = json.load(f)
    if os.environ.get("FACE_PGC_CACHE"):
        cfg["paths"]["cache_dir"] = os.environ["FACE_PGC_CACHE"]
    if os.environ.get("FACE_PGC_DINO_ROOT"):
        cfg["model"]["dino_pretrained_root"] = os.environ["FACE_PGC_DINO_ROOT"]
    if cfg["pipeline"] not in ("p3", "p3_mean", "p4"):
        raise SystemExit("Peak maps need a pipeline with PGCM (p3, p3_mean, p4)")
    cfg["model"]["gradient_checkpointing"] = False
    model = build_model(cfg).eval()
    load_trainable_state_dict(model, load_checkpoint(os.path.join(args.run_dir, "best.pth"))["model"])
    frame_net = model.frame_net if is_temporal(cfg["pipeline"]) else model

    cache = ClipCache(cfg["paths"]["cache_dir"], "test")
    rng = np.random.default_rng(0)
    chosen = []
    for m in [ORIGINAL] + METHODS:
        idx = [i for i, r in enumerate(cache.rows) if r["method"] == m]
        chosen += list(rng.choice(idx, size=min(args.n_per_method, len(idx)), replace=False))

    out_dir = os.path.join(args.run_dir, "visualizations")
    os.makedirs(out_dir, exist_ok=True)
    tf = create_eval_transforms(int(cfg["data"]["image_size"]))
    tiles = []
    for i in chosen:
        frame = cache.frame(i, 0)
        x = tf(Image.fromarray(frame)).unsqueeze(0)
        with torch.no_grad():
            parts = frame_net.forward_parts(x, return_maps=True)
        maps = parts["maps"]
        g = int(round(maps["s_rgb"].shape[1] ** 0.5))
        s_rgb = maps["s_rgb"][0].view(g, g).numpy()
        s_res = maps["s_res"][0].numpy()
        rgb_img = heat(frame, s_rgb)
        d = ImageDraw.Draw(rgb_img)
        cell = frame.shape[0] / g
        for flat in np.argsort(s_rgb.ravel())[::-1][: args.top_k]:
            r, c = divmod(int(flat), g)
            d.rectangle([c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], outline=(255, 0, 0), width=2)
        tile = Image.new("RGB", (frame.shape[1] * 3, frame.shape[0] + 18), "white")
        tile.paste(Image.fromarray(frame), (0, 18))
        tile.paste(rgb_img, (frame.shape[1], 18))
        tile.paste(heat(frame, s_res), (frame.shape[1] * 2, 18))
        p = torch.sigmoid(parts["logit"])[0, 0].item()
        ImageDraw.Draw(tile).text((4, 3), f"{cache.rows[i]['video_id']}  p(fake)={p:.3f}  "
                                          f"| face | RGB peaks | residual peaks", fill=(0, 0, 0))
        tiles.append(tile)
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), "white")
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    sheet.save(os.path.join(out_dir, "peak_maps.png"))
    print("Saved", os.path.join(out_dir, "peak_maps.png"))

    if is_temporal(cfg["pipeline"]):
        ctf = ClipEvalTransform(int(cfg["data"]["image_size"]))
        att = {}
        for i in chosen:
            x = ctf([Image.fromarray(f) for f in cache.clip(i)]).unsqueeze(0)
            maps = model.attention_maps(x)
            att[cache.rows[i]["video_id"]] = [m[0, 0, 1:].tolist() for m in maps]   # CLS -> frames, per layer
        with open(os.path.join(out_dir, "temporal_attention.json"), "w") as f:
            json.dump(att, f, indent=2)
        print("Saved", os.path.join(out_dir, "temporal_attention.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
