"""Step A4: one-time preprocessing into the uint8 clip cache. Resumable.

    python -m face_pgc.scripts.preprocess_ffpp --manifest ../data/manifest_c23.csv \
        --raw-root ../data/raw_ffpp --out ../data/cache/c23

C40 test (same frames and boxes as C23, so only the compression differs):
    python -m face_pgc.scripts.preprocess_ffpp --manifest ../data/manifest_c40_test.csv \
        --raw-root ../data/raw_ffpp_c40 --out ../data/cache/c40_test --splits test --reuse-from ../data/cache/c23
"""
import argparse
import json
import logging
import os
import sys

from ..data.cache import ClipCache
from ..data.ffpp_index import SPLITS, read_manifest
from ..data.preprocess import FaceDetector, process_split

logger = logging.getLogger("face_pgc.preprocess")

# Settings that change the clips themselves: a reused cache must match all of them.
CLIP_SETTINGS = ("n_frames", "stride", "size", "scale", "min_conf")


def check_reuse_settings(cache_dir: str, args) -> None:
    """Refuse to mix in clips made with different preprocessing settings (recorded in cache_meta.json)."""
    meta_path = os.path.join(cache_dir, "cache_meta.json")
    if not os.path.isfile(meta_path):
        raise SystemExit(f"{cache_dir} has no cache_meta.json, so its preprocessing settings can't be checked. "
                         "Only reuse caches written by preprocess_ffpp.")
    with open(meta_path) as f:
        meta = json.load(f)
    diff = {k: (meta.get(k), getattr(args, k)) for k in CLIP_SETTINGS if meta.get(k) != getattr(args, k)}
    if diff:
        raise SystemExit(f"{cache_dir} was made with different settings (cached, now): {diff}. "
                         "Rerun with the same settings, or don't reuse it.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--scale", type=float, default=1.3)
    ap.add_argument("--min-conf", type=float, default=0.9)
    ap.add_argument("--device", default="cpu", help="cpu, or cuda if a GPU is already running")
    ap.add_argument("--workers", default="auto",
                    help="parallel CPU worker processes ('auto' uses half of CPUs up to 24 on cpu, 1 on cuda)")
    ap.add_argument("--reuse-from", default=None, help="cache dir whose frame indices and boxes to reuse (C40)")
    ap.add_argument("--reuse-clips-from", nargs="*", default=[],
                    help="existing cache dir(s) of the same compression and settings whose clips to copy when "
                         "expanding data (pass the same dirs as download_subset --reuse-cache)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.reuse_from and args.reuse_clips_from:
        raise SystemExit("Use either --reuse-from or --reuse-clips-from, not both.")
    for d in args.reuse_clips_from:
        if os.path.abspath(d) == os.path.abspath(args.out):
            raise SystemExit("--reuse-clips-from must point to a different directory than --out (copy into a new dir).")
        check_reuse_settings(d, args)

    rows = read_manifest(args.manifest)
    os.makedirs(args.out, exist_ok=True)
    meta = vars(args).copy()
    with open(os.path.join(args.out, "cache_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    workers = (min(24, max(1, (os.cpu_count() or 2) // 2)) if args.device == "cpu" else 1) \
        if args.workers == "auto" else int(args.workers)
    detector = None
    for split in args.splits:
        split_rows = [r for r in rows if r["split"] == split]
        if not split_rows:
            continue
        split_rows.sort(key=lambda r: r["video_id"])
        reuse = None
        reuse_clips = None
        if args.reuse_from:
            ref = ClipCache(args.reuse_from, split)
            reuse = {r["video_id"]: r for r in ref.rows}
            missing = [r["video_id"] for r in split_rows if r["video_id"] not in reuse]
            if missing:
                raise SystemExit(f"{len(missing)} videos not in the reference cache, e.g. {missing[:3]}")
        elif args.reuse_clips_from:
            reuse_clips = [ClipCache(d, split) for d in args.reuse_clips_from
                           if os.path.isfile(os.path.join(d, f"{split}.npy"))] or None
        if detector is None and not args.reuse_from and (workers <= 1 or args.device != "cpu"):
            cached_ids = {r["video_id"] for c in (reuse_clips or []) for r in c.rows}
            if any(r["video_id"] not in cached_ids for r in split_rows):
                detector = FaceDetector(device=args.device)
        path = process_split(split_rows, args.raw_root, args.out, split, n_frames=args.n_frames,
                             stride=args.stride, size=args.size, scale=args.scale, min_conf=args.min_conf,
                             detector=detector, reuse=reuse, reuse_clips=reuse_clips,
                             workers=workers, device=args.device)
        logger.info("%s: %d clips -> %s", split, len(split_rows), path)
    logger.info("Done. Now run: python -m face_pgc.scripts.verify_cache --cache %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
