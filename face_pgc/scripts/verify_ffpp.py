"""Step A2: list the mirror's files WITHOUT downloading the videos, check its structure, and write the manifest.

File list sources (pick one):
  --dataset owner/name   list via the Kaggle CLI (`kaggle datasets files`), page by page
  --file-list paths.txt  one relative path per line (e.g. from the dataset's web page)
  --local-root DIR       walk a directory that is already on the Studio

    python -m face_pgc.scripts.verify_ffpp --dataset <owner/name> --out ../data/manifest_c23.csv
    python -m face_pgc.scripts.verify_ffpp ... --train-fraction 0.1 --eval-fraction 0.1 --out ../data/manifest_sanity.csv
"""
import argparse
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter

from ..data.ffpp_index import (METHODS, ORIGINAL, build_manifest, classify_path, index_files,
                               load_official_splits, summarize, write_manifest)

logger = logging.getLogger("face_pgc.verify_ffpp")


def kaggle_list(dataset: str, page_size: int = 200) -> list:
    paths, token, seen_tokens = [], None, set()
    while True:
        cmd = ["kaggle", "datasets", "files", dataset, "--csv", "--page-size", str(page_size)]
        if token:
            cmd += ["--page-token", token]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"kaggle datasets files failed: {out.stderr.strip() or out.stdout.strip()}")
        token = None
        for line in out.stdout.splitlines():
            m = re.match(r"\s*Next Page Token\s*=\s*(\S+)", line, re.IGNORECASE)
            if m:
                token = m.group(1)
                continue
            if not line or line.lower().startswith("name,"):
                continue
            paths.append(line.split(",")[0].strip().strip('"'))
        logger.info("Listed %d files so far", len(paths))
        if not token or token in seen_tokens:
            break
        seen_tokens.add(token)
    return paths


def local_list(root: str) -> list:
    out = []
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".mp4"):
                out.append(os.path.relpath(os.path.join(r, f), root).replace("\\", "/"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset")
    src.add_argument("--file-list")
    src.add_argument("--local-root")
    ap.add_argument("--compression", default="c23", choices=["c23", "c40", "raw", "c0"])
    ap.add_argument("--assume-compression", action="store_true",
                    help="accept a mirror that has no compression folders (you confirm it is --compression)")
    ap.add_argument("--splits-dir", default="../data/ffpp_splits")
    ap.add_argument("--train-fraction", type=float, default=0.25)
    ap.add_argument("--eval-fraction", type=float, default=1.0, help="fraction of val/test pairs (1.0 for real runs)")
    ap.add_argument("--only-splits", nargs="*", default=None, help="e.g. test (for the C40 test-only manifest)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.dataset:
        paths = kaggle_list(args.dataset)
    elif args.file_list:
        with open(args.file_list) as f:
            paths = [l.strip() for l in f if l.strip()]
    else:
        paths = local_list(args.local_root)
    logger.info("Mirror lists %d files", len(paths))

    infos = [classify_path(p) for p in paths]
    recognised = [i for i in infos if i]
    comps = Counter(i["compression"] for i in recognised)
    methods = Counter(i["method"] for i in recognised)
    logger.info("Recognised FF++ videos: %d | by method %s | by compression %s",
                len(recognised), dict(methods), dict(comps))
    if not recognised:
        raise SystemExit("No FF++ videos recognised. Check the mirror layout (see face_pgc/README.md).")
    if set(comps) == {None} and not args.assume_compression:
        raise SystemExit("The mirror has no c23/c40 folders. Check its description, then rerun with "
                         "--assume-compression if it really is " + args.compression)

    index = index_files(paths, args.compression)
    per_method = Counter(m for m, _ in index)
    for m in [ORIGINAL] + METHODS:
        n = per_method.get(m, 0)
        flag = "" if 950 <= n <= 1000 else "   <-- expected about 1000"
        logger.info("  %-15s %5d%s", m, n, flag)
    missing_methods = [m for m in [ORIGINAL] + METHODS if per_method.get(m, 0) == 0]
    if missing_methods:
        raise SystemExit(f"Mirror is missing whole methods: {missing_methods}")

    splits = load_official_splits(args.splits_dir)
    if args.only_splits:
        splits = {k: (v if k in args.only_splits else []) for k, v in splits.items()}
    fractions = {"train": args.train_fraction, "val": args.eval_fraction, "test": args.eval_fraction}
    rows = build_manifest(index, splits, fractions, args.subset_seed, allow_missing=args.allow_missing)
    write_manifest(rows, args.out)
    summary = summarize(rows)
    logger.info("Manifest written to %s: %s", args.out, json.dumps(summary))
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w") as f:
        json.dump({"compression": args.compression, "fractions": fractions, "subset_seed": args.subset_seed,
                   "counts": summary}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
