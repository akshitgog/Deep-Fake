"""Build the results table from saved test scores (never re-runs a model).

    python -m face_pgc.scripts.report --outputs ../outputs --out ../outputs/report

Writes report.md + report.json:
  * per pipeline: mean ± std over seeds of AUC, AP, accuracy, balanced accuracy, F1, EER
  * seed-0 95% bootstrap CIs (resampling whole pairs)
  * paired deltas: Δres = P2-P1, ΔPGC = P3-P2, Δpeak = P3-P3mean, Δtemporal = P4-P3 (per seed, plus the mean)
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

from ..utils.config import resolve_env_paths
from ..utils.metrics import compute_all_metrics, compute_auc
from ..utils.stats import bootstrap_ci, paired_bootstrap, seed_summary

PIPELINES = ["p1", "p2", "p3", "p3_mean", "p4"]
DELTAS = [("Δres", "p1", "p2"), ("ΔPGC", "p2", "p3"), ("Δpeak (lse vs mean)", "p3_mean", "p3"),
          ("Δtemporal", "p3", "p4")]
SHOW = ["auc", "ap", "acc", "balanced_acc", "f1", "eer"]


def load_runs(outputs: str, scores_name: str):
    runs = {}
    for path in glob.glob(os.path.join(outputs, "*", "seed*", f"{scores_name}_scores.csv")):
        pipe = os.path.basename(os.path.dirname(os.path.dirname(path)))
        seed = int(os.path.basename(os.path.dirname(path))[4:])
        with open(os.path.join(os.path.dirname(path), "test_metrics.json")) as f:
            thr = json.load(f)["val_threshold"]
        runs.setdefault(pipe, {})[seed] = (pd.read_csv(path, dtype={"pair_id": str}), thr)
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="${FACE_PGC_OUTPUTS:-${FACE_PGC_DRIVE:-..}/outputs}")
    ap.add_argument("--out", default="${FACE_PGC_OUTPUTS:-${FACE_PGC_DRIVE:-..}/outputs}/report")
    ap.add_argument("--scores", default="test", help="test or c40_test")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    args.outputs = resolve_env_paths(args.outputs)
    args.out = resolve_env_paths(args.out)
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.outputs, args.scores)
    report = {"scores": args.scores, "pipelines": {}, "deltas": {}}

    lines = [f"# Experiment 1 results ({args.scores}, video level)", "",
             "| Model | seeds | " + " | ".join(SHOW) + " | AUC 95% CI (seed 0) |",
             "|---|---|" + "---|" * len(SHOW) + "---|"]
    for pipe in PIPELINES:
        if pipe not in runs:
            continue
        per_seed = {s: compute_all_metrics(df["label"], df["score"], thr) for s, (df, thr) in runs[pipe].items()}
        summ = {k: seed_summary([m[k] for m in per_seed.values()]) for k in SHOW}
        ci = None
        if 0 in runs[pipe]:
            ci = bootstrap_ci(runs[pipe][0][0], compute_auc, n_boot=args.n_boot)
        report["pipelines"][pipe] = {"per_seed": per_seed, "summary": summ, "auc_ci_seed0": ci}
        cells = [f"{summ[k]['mean']:.4f} ± {summ[k]['std']:.4f}" for k in SHOW]
        ci_s = f"[{ci['lo']:.4f}, {ci['hi']:.4f}]" if ci else "-"
        lines.append(f"| {pipe} | {len(per_seed)} | " + " | ".join(cells) + f" | {ci_s} |")

    lines += ["", "## Paired AUC differences (same test videos, pairs resampled together)", "",
              "| Comparison | seed | ΔAUC | 95% CI | p (two-sided) |", "|---|---|---|---|---|"]
    for label, a, b in DELTAS:
        if a not in runs or b not in runs:
            continue
        seeds = sorted(set(runs[a]) & set(runs[b]))
        res = {s: paired_bootstrap(runs[a][s][0], runs[b][s][0], compute_auc, n_boot=args.n_boot, seed=s)
               for s in seeds}
        report["deltas"][label] = {"per_seed": res, "mean_delta": seed_summary([r["delta"] for r in res.values()])}
        for s, r in res.items():
            lines.append(f"| {label} ({b} − {a}) | {s} | {r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] "
                         f"| {r['p_two_sided']:.3f} |")

    lines += ["", "Thresholded metrics use the threshold chosen on validation for each run.",
              "A difference is only meaningful if its CI excludes 0 and it has the same sign across seeds."]
    with open(os.path.join(args.out, f"report_{args.scores}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, f"report_{args.scores}.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
