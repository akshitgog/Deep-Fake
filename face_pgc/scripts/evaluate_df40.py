"""Evaluate trained Experiment 1 Face-PGC checkpoints on Experiment 2 (DF40 OOD test sets).

    python -m face_pgc.scripts.evaluate_df40 --run-dir ../outputs/p3/seed0
    python -m face_pgc.scripts.evaluate_df40 --outputs ../outputs --report-only

Never modifies Experiment 1 files (TEST_DONE, test_metrics.json, checkpoints) and never tunes
thresholds or selects checkpoints on DF40. Writes outputs to <run-dir>/df40/ (or --out-dir).
"""
import argparse
import glob
import json
import logging
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from ..data.transforms import ClipEvalTransform, create_eval_transforms
from ..engine.checkpoint import load_checkpoint, load_trainable_state_dict
from ..models import build_model, is_temporal
from ..utils.config import resolve_env_paths
from ..utils.hardware import autocast_dtype
from ..utils.metrics import METRIC_NAMES, compute_all_metrics, compute_mean_metrics, format_metrics
from ..utils.stats import seed_summary

logger = logging.getLogger("face_pgc.evaluate_df40")

DEFAULT_DATA_ROOT = "/teamspace/studios/this_studio/data/df40"
DEFAULT_JSON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "json"))

DF40_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "FS": ("blendface_cdf", "faceswap_cdf", "simswap_cdf", "inswap_cdf", "deepfacelab"),
    "FR": ("fomm_cdf", "sadtalker_cdf", "wav2lip_cdf", "heygen"),
    "EFS_FE": ("whichisreal", "MidJourney", "CollabDiff"),
}

REPORT_METRICS = ["auc", "ap", "acc", "balanced_acc", "f1", "eer"]
_NUM_RE = re.compile(r"^\d+$")


def _frame_sort_key(path: str):
    stem = os.path.splitext(os.path.basename(path))[0]
    if _NUM_RE.match(stem):
        return (0, int(stem), stem)
    return (1, 0, stem)


def _label_from_name(name: str) -> int:
    low = name.lower()
    if low.endswith("_real"):
        return 0
    if low.endswith("_fake"):
        return 1
    raise ValueError(f"Cannot infer binary label from DF40 label name {name!r}")


def _resolve_frame_path(data_root: str, rel_path: str) -> str:
    if os.path.isabs(rel_path):
        return rel_path
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    return os.path.join(data_root, *parts)


def select_temporal_frames(ordered_frames: Sequence[str], max_frames: int) -> List[str]:
    """Keep up to max_frames ordered frames; uniformly subsample longer videos."""
    n = len(ordered_frames)
    if n <= max_frames:
        return list(ordered_frames)
    indices = np.linspace(0, n - 1, max_frames, dtype=int).tolist()
    return [ordered_frames[i] for i in indices]


def load_df40_items(
    json_path: str,
    data_root: str,
    split: str = "test",
    max_items_per_group: Optional[int] = None,
    stats_out: Optional[dict] = None,
) -> Tuple[str, List[dict]]:
    """Parse one DF40 manifest JSON and return (dataset_name, sorted_item_list)."""
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    if not raw:
        raise ValueError(f"Empty DF40 JSON: {json_path}")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    dataset_name = stem if stem in raw else next(iter(raw))

    items: List[dict] = []
    missing_examples: List[str] = []
    missing_count = 0
    skipped_frames = 0
    skipped_items = 0

    for group_name, splits in raw[dataset_name].items():
        split_dict = splits.get(split, {})
        if not isinstance(split_dict, dict):
            continue
        keys = sorted(split_dict.keys())
        if max_items_per_group is not None:
            keys = keys[:max_items_per_group]
        for item_id in keys:
            entry = split_dict[item_id]
            label_name = str(entry.get("label", group_name))
            label = _label_from_name(label_name)
            raw_frames = entry.get("frames", [])
            if not raw_frames:
                raise ValueError(f"{dataset_name}/{group_name}/{item_id} has no frames in split={split!r}")
            ordered_frames = sorted(
                (_resolve_frame_path(data_root, p) for p in raw_frames),
                key=_frame_sort_key,
            )
            valid_frames: List[str] = []
            for fp in ordered_frames:
                if not os.path.isfile(fp):
                    missing_count += 1
                    if len(missing_examples) < 5:
                        missing_examples.append(fp)
                elif os.path.getsize(fp) == 0:
                    skipped_frames += 1
                else:
                    valid_frames.append(fp)
            if not valid_frames:
                skipped_items += 1
                continue
            items.append({
                "item_id": str(item_id),
                "label": label,
                "label_name": label_name,
                "dataset": dataset_name,
                "frames": valid_frames,
            })

    if missing_count > 0:
        raise FileNotFoundError(
            f"{dataset_name}: {missing_count} frame files missing under {data_root}, "
            f"examples={missing_examples}"
        )
    if skipped_frames > 0:
        logger.warning(
            "%s: skipped %d empty (0-byte) image files (%d items with no valid frames).",
            dataset_name, skipped_frames, skipped_items,
        )
    if stats_out is not None:
        stats_out["skipped_unreadable_frames"] = skipped_frames
        stats_out["skipped_unreadable_items"] = skipped_items
    if not items:
        raise ValueError(f"No items found in {json_path} for split={split!r}")
    items.sort(key=lambda r: (r["label"], r["label_name"], r["item_id"]))
    return dataset_name, items


def open_rgb(path: str) -> Image.Image:
    """Load any image (.jpg, .jpeg, .png, .gif first frame) cleanly as RGB."""
    with Image.open(path) as img:
        return img.convert("RGB")


class DF40FrameDataset(Dataset):
    """Flattens items into individual frames for P1–P3-mean evaluation."""

    def __init__(self, items: Sequence[dict], image_size: int = 224):
        self.transform = create_eval_transforms(image_size)
        self.samples: List[Tuple[int, str]] = []
        for idx, item in enumerate(items):
            for fp in item["frames"]:
                self.samples.append((idx, fp))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        item_idx, fp = self.samples[i]
        return {"image": self.transform(open_rgb(fp)), "item_idx": item_idx}


class DF40ClipDataset(Dataset):
    """Yields temporally ordered clips [T, 6, H, W] (1 <= T <= n_frames) for P4 evaluation."""

    def __init__(self, items: Sequence[dict], max_frames: int = 8, image_size: int = 224):
        self.transform = ClipEvalTransform(image_size)
        self.clips: List[List[str]] = [select_temporal_frames(it["frames"], max_frames) for it in items]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> dict:
        imgs = [open_rgb(fp) for fp in self.clips[i]]
        return {"image": self.transform(imgs), "item_idx": i}


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups clip indices by clip length T so every batch stacks cleanly without zero-padding."""

    def __init__(self, lengths: Sequence[int], frame_budget: int, max_batch_size: Optional[int] = None):
        buckets: Dict[int, List[int]] = defaultdict(list)
        for idx, length in enumerate(lengths):
            buckets[int(length)].append(idx)
        self.batches: List[List[int]] = []
        for length in sorted(buckets):
            bs = max(1, frame_budget // max(1, length))
            if max_batch_size is not None:
                bs = min(bs, max_batch_size)
            idxs = buckets[length]
            for start in range(0, len(idxs), bs):
                self.batches.append(idxs[start:start + bs])

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


@torch.no_grad()
def _score_uncached_frame_level(
    model: torch.nn.Module,
    items: Sequence[dict],
    device: torch.device,
    image_size: int,
    batch_size: int,
    num_workers: int,
    precision: str,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = DF40FrameDataset(items, image_size=image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    amp = autocast_dtype(precision) if device.type == "cuda" else None
    sums = np.zeros(len(items), dtype=np.float64)
    counts = np.zeros(len(items), dtype=np.int64)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            logits = model(x)
        logits = logits.float().view(-1).cpu().numpy()
        idx = batch["item_idx"].numpy()
        np.add.at(sums, idx, logits)
        np.add.at(counts, idx, 1)
    if (counts == 0).any():
        raise RuntimeError("Some items received zero frame predictions")
    return sums / counts, counts


@torch.no_grad()
def _score_uncached_temporal(
    model: torch.nn.Module,
    items: Sequence[dict],
    device: torch.device,
    max_frames: int,
    image_size: int,
    frame_budget: int,
    max_batch_size: Optional[int],
    num_workers: int,
    precision: str,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = DF40ClipDataset(items, max_frames=max_frames, image_size=image_size)
    lengths = [len(c) for c in ds.clips]
    sampler = LengthBucketBatchSampler(lengths, frame_budget=frame_budget, max_batch_size=max_batch_size)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    amp = autocast_dtype(precision) if device.type == "cuda" else None
    logits_out = np.zeros(len(items), dtype=np.float64)
    seen = np.zeros(len(items), dtype=bool)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            logits = model(x)
        logits = logits.float().view(-1).cpu().numpy()
        idx = batch["item_idx"].numpy()
        logits_out[idx] = logits
        seen[idx] = True
    if not seen.all():
        raise RuntimeError("Some clips received no predictions")
    return logits_out, np.asarray(lengths, dtype=np.int64)


def predict_df40_dataset(
    model: torch.nn.Module,
    items: Sequence[dict],
    temporal: bool,
    device: torch.device,
    image_size: int = 224,
    n_frames: int = 8,
    batch_size: int = 64,
    temporal_frame_budget: int = 64,
    temporal_batch_override: Optional[int] = None,
    num_workers: int = 4,
    precision: str = "fp32",
    item_cache: Optional[Dict[Tuple[str, ...], Tuple[float, int]]] = None,
) -> pd.DataFrame:
    """Score one DF40 dataset, optionally reusing deterministic item scores across shared real subsets."""
    model.eval()
    eval_keys: List[Tuple[str, ...]] = []
    for it in items:
        frames = select_temporal_frames(it["frames"], n_frames) if temporal else it["frames"]
        eval_keys.append(tuple(frames))

    if item_cache is not None:
        uncached_idx = []
        seen_keys = set()
        for i, k in enumerate(eval_keys):
            if k not in item_cache and k not in seen_keys:
                uncached_idx.append(i)
                seen_keys.add(k)
    else:
        uncached_idx = list(range(len(items)))

    if uncached_idx:
        sub_items = [items[i] for i in uncached_idx]
        if temporal:
            sub_logits, sub_eval_counts = _score_uncached_temporal(
                model,
                sub_items,
                device=device,
                max_frames=n_frames,
                image_size=image_size,
                frame_budget=temporal_frame_budget,
                max_batch_size=temporal_batch_override,
                num_workers=num_workers,
                precision=precision,
            )
        else:
            sub_logits, sub_eval_counts = _score_uncached_frame_level(
                model,
                sub_items,
                device=device,
                image_size=image_size,
                batch_size=batch_size,
                num_workers=num_workers,
                precision=precision,
            )
        if item_cache is not None:
            for idx_pos, orig_idx in enumerate(uncached_idx):
                item_cache[eval_keys[orig_idx]] = (float(sub_logits[idx_pos]), int(sub_eval_counts[idx_pos]))
        else:
            logits = sub_logits
            eval_counts = sub_eval_counts

    if item_cache is not None:
        logits = np.array([item_cache[k][0] for k in eval_keys], dtype=np.float64)
        eval_counts = np.array([item_cache[k][1] for k in eval_keys], dtype=np.int64)

    scores = 1.0 / (1.0 + np.exp(-logits))
    return pd.DataFrame({
        "item_id": [it["item_id"] for it in items],
        "label": [it["label"] for it in items],
        "label_name": [it["label_name"] for it in items],
        "dataset": [it["dataset"] for it in items],
        "n_frames_raw": [len(it["frames"]) for it in items],
        "n_frames_eval": eval_counts.tolist(),
        "logit": logits,
        "score": scores,
    })


def summarize_dataset_scores(df: pd.DataFrame, val_threshold: float) -> dict:
    hist = {str(int(k)): int(v) for k, v in df["n_frames_eval"].value_counts().sort_index().items()}
    return {
        "n_items": int(len(df)),
        "n_real": int((df["label"] == 0).sum()),
        "n_fake": int((df["label"] == 1).sum()),
        "raw_frames_total": int(df["n_frames_raw"].sum()),
        "eval_frames_total": int(df["n_frames_eval"].sum()),
        "frames_per_item": {
            "min": int(df["n_frames_eval"].min()),
            "max": int(df["n_frames_eval"].max()),
            "mean": float(df["n_frames_eval"].mean()),
            "histogram": hist,
        },
        "at_val_threshold": compute_all_metrics(df["label"], df["score"], val_threshold),
        "at_0.5": compute_all_metrics(df["label"], df["score"], 0.5),
    }


def _resolve_dino_root_for_run(cfg: dict) -> None:
    env_root = os.environ.get("FACE_PGC_DINO_ROOT")
    if env_root:
        cfg["model"]["dino_pretrained_root"] = env_root
        return
    root = cfg["model"].get("dino_pretrained_root")
    if root and not os.path.isabs(root) and not os.path.exists(root):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        cand = os.path.abspath(os.path.join(repo_root, root))
        if os.path.exists(cand):
            cfg["model"]["dino_pretrained_root"] = cand


def _resolve_val_threshold(run_dir: str, cli_threshold: Optional[float]) -> Tuple[float, str]:
    if cli_threshold is not None:
        return float(cli_threshold), "cli_override"
    tm_path = os.path.join(run_dir, "test_metrics.json")
    if not os.path.isfile(tm_path):
        raise FileNotFoundError(
            f"Missing {tm_path}; run Experiment 1 evaluate.py first (never tune thresholds on DF40), "
            f"or pass --val-threshold explicitly for a smoke check."
        )
    with open(tm_path, encoding="utf-8") as f:
        tm = json.load(f)
    return float(tm["val_threshold"]), tm_path


def evaluate_run(
    run_dir: str,
    data_root: str = DEFAULT_DATA_ROOT,
    json_dir: str = DEFAULT_JSON_DIR,
    out_dir: Optional[str] = None,
    datasets: Optional[Sequence[str]] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    force: bool = False,
    val_threshold: Optional[float] = None,
    max_items_per_group: Optional[int] = None,
    dedup: bool = True,
    hf_config=None,
) -> dict:
    """Evaluate one Experiment 1 checkpoint on DF40 JSONs, writing under <run_dir>/df40/ (or out_dir)."""
    run_dir = os.path.abspath(run_dir)
    out_dir = os.path.abspath(out_dir or os.path.join(run_dir, "df40"))
    metrics_path = os.path.join(out_dir, "df40_metrics.json")
    if os.path.isfile(metrics_path) and not force:
        logger.info("DF40 already evaluated for %s (%s exists; pass --force to re-run).", run_dir, metrics_path)
        with open(metrics_path, encoding="utf-8") as f:
            return json.load(f)

    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if hf_config is None:
        _resolve_dino_root_for_run(cfg)

    thr, thr_source = _resolve_val_threshold(run_dir, val_threshold)

    json_paths = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    if not json_paths:
        raise FileNotFoundError(f"No JSON manifests found in {json_dir}")
    if datasets:
        wanted = set(datasets)
        json_paths = [p for p in json_paths if os.path.splitext(os.path.basename(p))[0] in wanted]
        found_names = {os.path.splitext(os.path.basename(p))[0] for p in json_paths}
        missing = sorted(wanted - found_names)
        if missing:
            raise FileNotFoundError(f"Requested DF40 JSONs not found in {json_dir}: {missing}")

    # Validate all requested JSON manifests & files exist before loading the backbone.
    parsed = []
    for jp in json_paths:
        st = {}
        ds_name, ds_items = load_df40_items(jp, data_root, split="test",
                                            max_items_per_group=max_items_per_group, stats_out=st)
        parsed.append((ds_name, ds_items, st))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = cfg.get("resolved", {}).get("precision", "fp32") if device.type == "cuda" else "fp32"
    cfg["model"]["gradient_checkpointing"] = False
    model = build_model(cfg, hf_config=hf_config).to(device)
    state = load_checkpoint(os.path.join(run_dir, "best.pth"))
    load_trainable_state_dict(model, state["model"])

    temporal = is_temporal(cfg["pipeline"])
    size = int(cfg["data"]["image_size"])
    n_frames = int(cfg["data"]["n_frames"])
    cfg_eval_bs = int(cfg["eval"]["batch_size"])
    eff_bs = int(batch_size) if batch_size is not None else cfg_eval_bs
    temporal_frame_budget = max(n_frames, min(64, cfg_eval_bs * n_frames)) if batch_size is None else batch_size * n_frames
    workers = min(8, os.cpu_count() or 1) if num_workers is None else int(num_workers)

    os.makedirs(out_dir, exist_ok=True)
    item_cache = {} if dedup else None
    per_dataset: Dict[str, dict] = {}
    for ds_name, items, ds_stats in parsed:
        df = predict_df40_dataset(
            model,
            items,
            temporal=temporal,
            device=device,
            image_size=size,
            n_frames=n_frames,
            batch_size=eff_bs,
            temporal_frame_budget=temporal_frame_budget,
            temporal_batch_override=batch_size,
            num_workers=workers,
            precision=precision,
            item_cache=item_cache,
        )
        df.to_csv(os.path.join(out_dir, f"{ds_name}_scores.csv"), index=False)
        summ = summarize_dataset_scores(df, thr)
        summ.update(ds_stats)
        per_dataset[ds_name] = summ
        logger.info(
            "[%s] n=%d | val_thr(%.4f): %s | 0.5: %s",
            ds_name,
            summ["n_items"],
            thr,
            format_metrics(summ["at_val_threshold"]),
            format_metrics(summ["at_0.5"]),
        )

    macro_val = compute_mean_metrics({k: v["at_val_threshold"] for k, v in per_dataset.items()})
    macro_half = compute_mean_metrics({k: v["at_0.5"] for k, v in per_dataset.items()})
    family_macro = {}
    for fam, members in DF40_FAMILIES.items():
        present = [m for m in members if m in per_dataset]
        if present:
            family_macro[fam] = {
                "datasets": present,
                "at_val_threshold": compute_mean_metrics({m: per_dataset[m]["at_val_threshold"] for m in present}),
                "at_0.5": compute_mean_metrics({m: per_dataset[m]["at_0.5"] for m in present}),
            }

    results = {
        "run_dir": run_dir,
        "name": cfg.get("name"),
        "pipeline": cfg["pipeline"],
        "seed": int(cfg.get("seed", 0)),
        "best_checkpoint": state.get("tag"),
        "val_threshold": thr,
        "val_threshold_source": thr_source,
        "n_frames_cap": n_frames,
        "datasets": per_dataset,
        "macro_mean": {"at_val_threshold": macro_val, "at_0.5": macro_half},
        "family_macro_mean": family_macro,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def summarize_df40_runs(outputs_dir: str, out_dir: str, threshold_key: str = "at_val_threshold") -> dict:
    """Aggregate existing <outputs>/**/df40/df40_metrics.json files into df40_report.{md,json}."""
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(outputs_dir, "**", "df40", "df40_metrics.json"), recursive=True))
    grouped: Dict[str, Dict[int, dict]] = defaultdict(dict)
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            m = json.load(f)
        key = m.get("name") or m.get("pipeline")
        grouped[key][int(m.get("seed", 0))] = m

    report = {"outputs_dir": os.path.abspath(outputs_dir), "threshold_key": threshold_key, "pipelines": {}}
    lines = [
        f"# Experiment 2 — DF40 OOD Evaluation ({threshold_key})",
        "",
        "| Run/Pipeline | seeds | " + " | ".join(REPORT_METRICS) + " | FS AUC | FR AUC | EFS/FE AUC |",
        "|---|---|" + "---|" * len(REPORT_METRICS) + "---|---|---|",
    ]

    for key in sorted(grouped):
        seeds_map = grouped[key]
        macros = [seeds_map[s]["macro_mean"][threshold_key] for s in sorted(seeds_map)]
        summ = {k: seed_summary([m[k] for m in macros]) for k in METRIC_NAMES}
        fam_summ = {}
        for fam in DF40_FAMILIES:
            vals = [
                seeds_map[s]["family_macro_mean"][fam][threshold_key]["auc"]
                for s in sorted(seeds_map)
                if fam in seeds_map[s].get("family_macro_mean", {})
            ]
            if vals:
                fam_summ[fam] = seed_summary(vals)
        ds_names = sorted({ds for s in seeds_map.values() for ds in s["datasets"]})
        per_ds = {}
        for ds in ds_names:
            ds_vals = [seeds_map[s]["datasets"][ds][threshold_key] for s in sorted(seeds_map) if ds in seeds_map[s]["datasets"]]
            per_ds[ds] = {k: seed_summary([v[k] for v in ds_vals]) for k in REPORT_METRICS}
        report["pipelines"][key] = {
            "seeds": sorted(seeds_map),
            "macro_summary": summ,
            "family_auc_summary": fam_summ,
            "per_dataset": per_ds,
        }
        cells = [f"{summ[k]['mean']:.4f} ± {summ[k]['std']:.4f}" for k in REPORT_METRICS]
        fam_cells = [
            f"{fam_summ[f]['mean']:.4f} ± {fam_summ[f]['std']:.4f}" if f in fam_summ else "-"
            for f in ("FS", "FR", "EFS_FE")
        ]
        lines.append(f"| {key} | {len(seeds_map)} | " + " | ".join(cells + fam_cells) + " |")

    md_text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "df40_report.md"), "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(os.path.join(out_dir, "df40_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _discover_finished_runs(outputs_dir: str) -> List[str]:
    runs = []
    for tm in sorted(glob.glob(os.path.join(outputs_dir, "**", "test_metrics.json"), recursive=True)):
        rdir = os.path.dirname(tm)
        if os.path.isfile(os.path.join(rdir, "best.pth")) and os.path.isfile(os.path.join(rdir, "config.json")):
            runs.append(rdir)
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Face-PGC checkpoints on DF40 OOD test JSONs.")
    ap.add_argument("--run-dir", default=None, help="single Experiment 1 run directory containing best.pth & config.json")
    ap.add_argument("--outputs", default=None, help="outputs root to evaluate all finished runs and/or build report")
    ap.add_argument("--report-only", action="store_true", help="only aggregate existing df40_metrics.json under --outputs")
    ap.add_argument("--report-out", default=None, help="report directory (default: <outputs>/df40_report)")
    ap.add_argument("--out-dir", default=None, help="override output directory for --run-dir (default: <run-dir>/df40)")
    ap.add_argument("--data-root", default=os.environ.get("FACE_PGC_DF40_ROOT", DEFAULT_DATA_ROOT))
    ap.add_argument("--json-dir", default=DEFAULT_JSON_DIR)
    ap.add_argument("--datasets", nargs="*", default=None, help="optional subset of DF40 JSON stems to evaluate")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--val-threshold", type=float, default=None,
                    help="explicit threshold override (only when test_metrics.json is absent in smoke checks)")
    ap.add_argument("--max-items-per-group", type=int, default=None,
                    help="optional cap per real/fake group for quick smoke tests")
    ap.add_argument("--no-dedup", action="store_true", help="disable item score reuse across shared Celeb-DF reals")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    data_root = resolve_env_paths(args.data_root)
    json_dir = resolve_env_paths(args.json_dir)

    if args.run_dir:
        evaluate_run(
            run_dir=args.run_dir,
            data_root=data_root,
            json_dir=json_dir,
            out_dir=args.out_dir,
            datasets=args.datasets,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            force=args.force,
            val_threshold=args.val_threshold,
            max_items_per_group=args.max_items_per_group,
            dedup=not args.no_dedup,
        )
        return 0

    if not args.outputs:
        ap.error("Provide --run-dir or --outputs")

    outputs_dir = resolve_env_paths(args.outputs)
    if not args.report_only:
        runs = _discover_finished_runs(outputs_dir)
        if not runs:
            logger.warning("No finished runs (with best.pth + test_metrics.json) found under %s", outputs_dir)
        for rdir in runs:
            evaluate_run(
                run_dir=rdir,
                data_root=data_root,
                json_dir=json_dir,
                datasets=args.datasets,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                force=args.force,
                val_threshold=args.val_threshold,
                max_items_per_group=args.max_items_per_group,
                dedup=not args.no_dedup,
            )

    report_out = resolve_env_paths(args.report_out) if args.report_out else os.path.join(outputs_dir, "df40_report")
    summarize_df40_runs(outputs_dir, report_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
