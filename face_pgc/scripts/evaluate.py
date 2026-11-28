"""Evaluate a finished run's best.pth: pick the threshold on validation, then score the test set ONCE.

    python -m face_pgc.scripts.evaluate --run-dir ../outputs/p3/seed0 [--c40] [--force]

Writes test_scores.csv, test_metrics.json (and the c40_* versions). A TEST_DONE marker stops the test
set being re-scored accidentally while you are still iterating; --force overrides it.
"""
import argparse
import json
import logging
import os
import sys

import torch

from ..data.cache import ClipCache
from ..data.datasets import ClipDataset, FrameDataset
from ..engine.checkpoint import load_checkpoint, load_trainable_state_dict
from ..engine.evaluate import predict_videos, summarize
from ..models import build_model, is_temporal
from ..utils.metrics import format_metrics, select_threshold

logger = logging.getLogger("face_pgc.evaluate")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--c40", action="store_true", help="also score the C40 test cache (no retraining)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    with open(os.path.join(args.run_dir, "config.json")) as f:
        cfg = json.load(f)
    for env_key, section, key in (("FACE_PGC_CACHE", "paths", "cache_dir"),
                                  ("FACE_PGC_C40_CACHE", "paths", "c40_cache_dir"),
                                  ("FACE_PGC_DINO_ROOT", "model", "dino_pretrained_root")):
        if os.environ.get(env_key):
            cfg[section][key] = os.environ[env_key]
    marker = os.path.join(args.run_dir, "TEST_DONE")
    if os.path.isfile(marker) and not args.force:
        logger.info("Test already scored for %s (delete TEST_DONE or pass --force).", args.run_dir)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = cfg["resolved"]["precision"] if device.type == "cuda" else "fp32"
    cfg["model"]["gradient_checkpointing"] = False
    model = build_model(cfg).to(device)
    state = load_checkpoint(os.path.join(args.run_dir, "best.pth"))
    load_trainable_state_dict(model, state["model"])
    logger.info("Loaded best.pth (%s, val AUC %.4f)", state.get("tag"), state.get("val_auc", float("nan")))

    Dataset = ClipDataset if is_temporal(cfg["pipeline"]) else FrameDataset
    size = int(cfg["data"]["image_size"])
    bs = int(cfg["eval"]["batch_size"])

    def score(cache_dir, split):
        ds = Dataset(ClipCache(cache_dir, split), train=False, image_size=size)
        return predict_videos(model, ds, device, batch_size=bs, num_workers=args.num_workers, precision=precision)

    val_df = score(cfg["paths"]["cache_dir"], "val")
    thr = select_threshold(val_df["label"], val_df["score"])
    logger.info("Threshold chosen on validation (max balanced accuracy): %.4f", thr)

    results = {"best_checkpoint": state.get("tag"), "val_threshold": thr,
               "val": summarize(val_df, thr)}
    sets = [("test", cfg["paths"]["cache_dir"])]
    if args.c40:
        sets.append(("c40_test", cfg["paths"]["c40_cache_dir"]))
    for name, cache_dir in sets:
        df = score(cache_dir, "test")
        df.to_csv(os.path.join(args.run_dir, f"{name}_scores.csv"), index=False)
        results[name] = {"at_val_threshold": summarize(df, thr), "at_0.5": summarize(df, 0.5)}
        logger.info("[%s] %s", name, format_metrics(results[name]["at_val_threshold"]["overall"]))

    with open(os.path.join(args.run_dir, "test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    open(marker, "w").close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
