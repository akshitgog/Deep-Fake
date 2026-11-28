"""Make a smaller cache (e.g. for the ~10% sanity run) by taking a fraction of PAIRS from an existing cache.
No re-download and no re-preprocessing: the clips are copied straight from the memmaps.

    python -m face_pgc.scripts.subset_cache --src ../data/cache/c23 --dst ../data/cache_sanity/c23 --fraction 0.4
(0.4 of the 25% cache = 10% of FF++ train; val/test are cut by the same fraction.)
"""
import argparse
import csv
import json
import logging
import os
import random
import sys

import numpy as np

from ..data.cache import ClipCache
from ..data.preprocess import INDEX_FIELDS

logger = logging.getLogger("face_pgc.subset_cache")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    os.makedirs(args.dst, exist_ok=True)

    for split in args.splits:
        src = ClipCache(args.src, split)
        pairs = sorted({r["pair_id"] for r in src.rows})
        keep_pairs = set(random.Random(args.seed).sample(pairs, max(1, round(len(pairs) * args.fraction))))
        keep = [i for i, r in enumerate(src.rows) if r["pair_id"] in keep_pairs]
        out = np.lib.format.open_memmap(os.path.join(args.dst, f"{split}.npy"), mode="w+", dtype=np.uint8,
                                        shape=(len(keep),) + src.array.shape[1:])
        with open(os.path.join(args.dst, f"{split}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            w.writeheader()
            for new_i, old_i in enumerate(keep):
                out[new_i] = src.array[old_i]
                r = dict(src.rows[old_i])
                r["cache_idx"] = new_i
                for k in ("frame_idx", "box", "det_conf"):
                    r[k] = json.dumps(r[k])
                w.writerow({k: r[k] for k in INDEX_FIELDS})
        out.flush()
        logger.info("%s: kept %d of %d pairs (%d clips)", split, len(keep_pairs), len(pairs), len(keep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
