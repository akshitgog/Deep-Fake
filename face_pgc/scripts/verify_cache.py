"""Step A5: check the cache before deleting the raw videos. Writes a preview grid per split for a visual check.

    python -m face_pgc.scripts.verify_cache --cache ../data/cache/c23
"""
import argparse
import logging
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

from ..data.cache import ClipCache
from ..data.ffpp_index import SPLITS, check_no_leakage

logger = logging.getLogger("face_pgc.verify_cache")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument("--max-no-face", type=float, default=0.02, help="max fraction of clips with no face found")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    all_rows, problems = [], []
    rng = np.random.default_rng(0)
    for split in args.splits:
        if not os.path.isfile(os.path.join(args.cache, f"{split}.npy")):
            continue
        c = ClipCache(args.cache, split)
        all_rows += c.rows
        counts = Counter(r["method"] for r in c.rows)
        no_face = [r["video_id"] for r in c.rows if not r["det_ok"]]
        logger.info("%s: %d clips, shape %s, methods %s, no-face %d", split, len(c), c.array.shape,
                    dict(counts), len(no_face))
        if len(no_face) / max(1, len(c)) > args.max_no_face:
            problems.append(f"{split}: {len(no_face)} clips without a detected face, e.g. {no_face[:3]}")
        means = np.array([c.array[i, 0].mean() for i in range(len(c))])
        blank = int((means < 2).sum())
        if blank:
            problems.append(f"{split}: {blank} clips look blank (mean pixel < 2)")
        pick = rng.choice(len(c), size=min(8, len(c)), replace=False)
        grid = np.concatenate([np.concatenate(list(c.array[i, :: max(1, c.n_frames // 4)][:4]), axis=1)
                               for i in pick], axis=0)
        out = os.path.join(args.cache, f"preview_{split}.png")
        Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(out)
        logger.info("Preview: %s", out)
    check_no_leakage(all_rows)
    if problems:
        for p in problems:
            logger.error(p)
        return 1
    logger.info("Cache OK. Look at the preview images, then the raw videos can be deleted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
