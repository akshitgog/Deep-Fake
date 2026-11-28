"""Run the job queue in the background: train + evaluate each (pipeline, seed), skipping finished jobs,
resuming interrupted ones, and stopping before the credit limit.

    python -m face_pgc.scripts.run_queue --estimate --timing-dir ../outputs/sanity     # cost first
    nohup python -m face_pgc.scripts.run_queue --c40 > ../outputs/queue.log 2>&1 &     # then run

Each job runs as a separate process, so one crash doesn't stop the queue. Spending is recorded in a
ledger (wall-clock hours x price_per_hour), which carries over between GPU sessions.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time

import yaml

from ..data.cache import ClipCache
from ..utils.config import load_config, resolve_env_paths

logger = logging.getLogger("face_pgc.queue")
QUEUE_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "queue.yaml")
FINAL = {"done", "diverged", "failed"}
# Pipelines to borrow timing from when one has no sanity measurement of its own (P3 is the slowest
# frame-level model, so borrowing it keeps the estimate an upper bound).
TIMING_FALLBACK = {"p1": ["p2", "p3"], "p2": ["p3"], "p3": [], "p3_mean": ["p3"], "p4": []}


def job_dir(cfg, seed):
    return os.path.join(cfg["paths"]["outputs"], cfg["name"], f"seed{seed}")


def status_of(run_dir):
    p = os.path.join(run_dir, "STATUS")
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        return json.load(f)["status"]


def load_ledger(path):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {"spent_credits": 0.0, "entries": []}


def save_ledger(path, ledger):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(ledger, f, indent=2)


def estimate_hours(cfg, timing_dir):
    """Upper bound for one job: max_epochs x (train + val) + one test pass, from the sanity timing."""
    pipe = cfg["pipeline"]
    for name in [pipe] + TIMING_FALLBACK.get(pipe, []):
        p = os.path.join(timing_dir, name, "seed0", "timing.json")
        if os.path.isfile(p):
            with open(p) as f:
                t = json.load(f)
            break
    else:
        return None
    cache = cfg["paths"]["cache_dir"]
    n_frames = cfg["data"]["n_frames"]
    train_frames = len(ClipCache(cache, "train")) * n_frames
    val_frames = len(ClipCache(cache, "val")) * n_frames
    test_frames = len(ClipCache(cache, "test")) * n_frames
    sec_per_train_frame = t["median_batch_sec"] / t["frames_per_batch"]
    sec_per_eval_frame = t["val_eval_sec"] / t["val_frames"]
    epochs = int(cfg["train"]["max_epochs"])
    sec = epochs * (train_frames * sec_per_train_frame + val_frames * sec_per_eval_frame)
    sec += 2 * val_frames * sec_per_eval_frame + test_frames * sec_per_eval_frame   # evaluate.py
    return 1.1 * sec / 3600 + 0.05                                                   # +10% and model loading


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=QUEUE_DEFAULT)
    ap.add_argument("--estimate", action="store_true", help="print the estimated cost and exit")
    ap.add_argument("--timing-dir", default="${FACE_PGC_OUTPUTS:-${FACE_PGC_DRIVE:-..}/outputs}/sanity",
                    help="where the sanity run wrote timing.json")
    ap.add_argument("--c40", action="store_true", help="also score the C40 test cache after training")
    ap.add_argument("--shutdown", action="store_true", help="stop the Studio machine when the queue ends")
    args = ap.parse_args(argv)
    args.timing_dir = resolve_env_paths(args.timing_dir)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    with open(args.queue) as f:
        q = resolve_env_paths(yaml.safe_load(f))
    budget = q["budget"]
    price = budget.get("price_per_hour")
    limit = float(budget["credit_limit"])
    ledger = load_ledger(budget["ledger"])

    plan = []
    for job in q["jobs"]:
        cfg = load_config(job["config"])
        cfg["seed"] = job["seed"]
        rd = job_dir(cfg, job["seed"])
        plan.append((job, cfg, rd, status_of(rd), estimate_hours(cfg, args.timing_dir)))

    if args.estimate:
        total = 0.0
        print(f"{'job':<16}{'status':<12}{'est. hours':>11}{'est. credits':>14}")
        for job, cfg, rd, st, hrs in plan:
            name = f"{job['config']}/seed{job['seed']}"
            if st in FINAL:
                print(f"{name:<16}{st:<12}{'-':>11}{'-':>14}")
                continue
            cr = hrs * price if (hrs is not None and price) else None
            total += cr or 0.0
            print(f"{name:<16}{st or 'todo':<12}{(f'{hrs:.2f}' if hrs else '?'):>11}"
                  f"{(f'{cr:.2f}' if cr is not None else '?'):>14}")
        print(f"\nAlready spent: {ledger['spent_credits']:.2f}  |  remaining queue (upper bound): {total:.2f}"
              f"  |  limit: {limit:.2f}")
        if not price:
            print("Set budget.price_per_hour in queue.yaml to get credit estimates.")
        return 0

    if not price:
        raise SystemExit("Set budget.price_per_hour in queue.yaml first (credits/hour of this machine).")

    stopped_early = False
    for job, cfg, rd, st, hrs in plan:
        name = f"{job['config']}/seed{job['seed']}"
        st = status_of(rd)
        if st in FINAL and os.path.isfile(os.path.join(rd, "TEST_DONE")):
            logger.info("skip %s (%s)", name, st)
            continue
        est = (hrs or 1.0) * price
        if ledger["spent_credits"] + est > limit:
            logger.warning("Stopping: %s would need ~%.2f credits; spent %.2f of %.2f.",
                           name, est, ledger["spent_credits"], limit)
            stopped_early = True
            break
        t0 = time.time()
        code = 0
        if st not in FINAL:
            logger.info("=== train %s (est. %.2f h) ===", name, hrs or float("nan"))
            code = subprocess.call([sys.executable, "-m", "face_pgc.scripts.train",
                                    "--config", job["config"], "--seed", str(job["seed"])])
        if code == 0 and status_of(rd) == "done":
            cmd = [sys.executable, "-m", "face_pgc.scripts.evaluate", "--run-dir", rd]
            if args.c40:
                cmd.append("--c40")
            code = subprocess.call(cmd)
        if code == 2:
            logger.warning("%s stopped by its time budget or SIGTERM; it will resume next time.", name)
        elif code != 0 and status_of(rd) not in FINAL:
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "STATUS"), "w") as f:
                json.dump({"status": "failed", "exit_code": code}, f)
        spent = (time.time() - t0) / 3600 * price
        ledger["spent_credits"] += spent
        ledger["entries"].append({"job": name, "hours": (time.time() - t0) / 3600, "credits": spent,
                                  "exit_code": code, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        save_ledger(budget["ledger"], ledger)
        if code == 2:
            stopped_early = True
            break                                   # the machine is probably being reclaimed

    if not stopped_early:
        open(os.path.join(os.path.dirname(os.path.abspath(budget["ledger"])), "ALL_DONE"), "w").close()
    logger.info("Queue finished. Credits spent so far (estimated from wall time): %.2f", ledger["spent_credits"])
    if args.shutdown:
        try:
            from lightning_sdk import Studio

            Studio().stop()
        except Exception as e:  # noqa: BLE001 - fall back to the Studio's auto-sleep
            logger.warning("Could not stop the Studio automatically (%s); auto-sleep will stop it.", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
