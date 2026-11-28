"""Step A3: download ONLY the videos in the manifest, straight onto the Studio, one file at a time.

    python -m face_pgc.scripts.download_subset --dataset <owner/name> --manifest ../data/manifest_c23.csv \
        --raw-root ../data/raw_ffpp

Restarts are safe: finished files are recorded in <raw-root>/download_done.txt and skipped.
Each file is checked after download (it opens, it has frames, and its codec is reported).
If the mirror is a single zip you already have on the Studio, use --from-zip to extract only the needed files.
"""
import argparse
import concurrent.futures as cf
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

from ..data.ffpp_index import read_manifest

logger = logging.getLogger("face_pgc.download")
_lock = threading.Lock()


def video_ok(path: str):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return False, "cannot open"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")
    ok, _ = cap.read()
    cap.release()
    if not ok or n <= 0:
        return False, f"no frames (n={n})"
    return True, codec


def _find_downloaded(tmp_dir: str, basename: str):
    """Locate the downloaded file inside a private temp dir, unzipping it if Kaggle zipped it.
    Works whether Kaggle keeps the folder path or saves just the bare filename."""
    for root, _, files in os.walk(tmp_dir):
        for f in files:
            if f == basename + ".zip" or (f.endswith(".zip") and f[:-4] == os.path.splitext(basename)[0]):
                z = os.path.join(root, f)
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(root)
                os.remove(z)
    for root, _, files in os.walk(tmp_dir):
        if basename in files:
            return os.path.join(root, basename)
    return None


def download_one(dataset: str, rel_path: str, raw_root: str, retries: int = 4) -> str:
    dest_dir = os.path.join(raw_root, os.path.dirname(rel_path))
    dest = os.path.join(raw_root, rel_path)
    os.makedirs(dest_dir, exist_ok=True)
    tmp_root = os.path.join(raw_root, ".download_tmp")
    os.makedirs(tmp_root, exist_ok=True)
    for attempt in range(1, retries + 1):
        # A private, empty folder per download: FF++ methods share filenames (e.g. 001_870.mp4 exists in
        # all four), so parallel downloads into one shared folder could overwrite each other's files.
        tmp_dir = tempfile.mkdtemp(dir=tmp_root)
        try:
            cmd = ["kaggle", "datasets", "download", dataset, "-f", rel_path, "-p", tmp_dir, "--quiet", "--force"]
            out = subprocess.run(cmd, capture_output=True, text=True)
            got = _find_downloaded(tmp_dir, os.path.basename(rel_path)) if out.returncode == 0 else None
            if got is not None:
                os.replace(got, dest)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if out.returncode == 0 and os.path.isfile(dest) and os.path.getsize(dest) > 0:
            ok, info = video_ok(dest)
            if ok:
                return info
            logger.warning("Downloaded file is broken (%s): %s", info, rel_path)
        else:
            logger.warning("Attempt %d failed for %s: %s", attempt, rel_path, (out.stderr or out.stdout).strip()[:300])
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"Failed to download {rel_path} after {retries} attempts")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--reuse-cache", nargs="*", default=[],
                    help="existing cache dir(s) whose already-processed video_ids can be skipped")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="Kaggle owner/name")
    src.add_argument("--from-zip", help="extract only the manifest's files from a zip already on the Studio")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    rows = read_manifest(args.manifest)
    cached_ids = set()
    for cache_dir in args.reuse_cache:
        from ..data.cache import ClipCache
        from ..data.ffpp_index import SPLITS

        for split in SPLITS:
            if os.path.isfile(os.path.join(cache_dir, f"{split}.csv")) and os.path.isfile(os.path.join(cache_dir, f"{split}.npy")):
                cached_ids.update(r["video_id"] for r in ClipCache(cache_dir, split).rows)
    os.makedirs(args.raw_root, exist_ok=True)
    done_path = os.path.join(args.raw_root, "download_done.txt")
    done = set()
    if os.path.isfile(done_path):
        with open(done_path) as f:
            done = {l.strip() for l in f if l.strip()}
    todo = [r["rel_path"] for r in rows
            if r["video_id"] not in cached_ids
            and (r["rel_path"] not in done or not os.path.isfile(os.path.join(args.raw_root, r["rel_path"])))]
    logger.info("%d videos in manifest, %d already cached, %d already downloaded, %d to fetch",
                len(rows), sum(1 for r in rows if r["video_id"] in cached_ids),
                sum(1 for r in rows if r["video_id"] not in cached_ids and r["rel_path"] in done
                    and os.path.isfile(os.path.join(args.raw_root, r["rel_path"]))),
                len(todo))

    codecs = {}

    def record(rel, codec):
        with _lock:
            codecs[codec] = codecs.get(codec, 0) + 1
            with open(done_path, "a") as f:
                f.write(rel + "\n")

    if args.from_zip:
        with zipfile.ZipFile(args.from_zip) as zf:
            names = set(zf.namelist())
            for rel in todo:
                if rel not in names:
                    raise SystemExit(f"{rel} not in {args.from_zip}")
                zf.extract(rel, args.raw_root)
                ok, info = video_ok(os.path.join(args.raw_root, rel))
                if not ok:
                    raise SystemExit(f"Broken video in zip: {rel} ({info})")
                record(rel, info)
    else:
        failed = []
        with cf.ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(download_one, args.dataset, rel, args.raw_root): rel for rel in todo}
            for i, fut in enumerate(cf.as_completed(futs), 1):
                rel = futs[fut]
                try:
                    record(rel, fut.result())
                except Exception as e:  # noqa: BLE001 - keep going, report at the end
                    failed.append(rel)
                    logger.error("%s", e)
                if i % 50 == 0:
                    logger.info("%d / %d", i, len(todo))
        if failed:
            logger.error("%d files failed; rerun the same command to retry them.", len(failed))
            return 1
    logger.info("Codecs seen in this run: %s (FF++ C23 should be H.264: 'avc1' / 'h264')", codecs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
