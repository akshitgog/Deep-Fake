# Face-PGC: Experiment 1 runbook (Lightning AI Studio — 2 Studios + Lightning Drive)

Face-PGC adapts PGC (Peak-Guided Calibration, ICML 2026) to face-manipulation deepfakes. This runbook trains pipelines P1–P4 and the P3-mean control on **25% of FF++ C23 train pairs** (90/360 pairs = 900 train videos), then validates and tests on the full official FF++ val/test splits (700 / 700 videos; 2,300 videos total).

| Pipeline | Model |
|---|---|
| P1 | DINOv2 global features only |
| P2 | P1 plus the residual stream |
| P3 | P2 plus PGCM (the full PGC model) |
| P3-mean | P3 with mean pooling instead of peak pooling (a control) |
| P4 | P3 plus a temporal Transformer over 8 frames |

The code keeps PGC's execution logic: the `train.py` loop, `PGCTrainer` steps, transform chain and forward pass. The only changes are bug fixes and additions, and each derived file's header lists them. Code derived from PGC is Apache-2.0; see `NOTICE`.

**Run every command from the repo root (`Deep-Fake/`).**
With two Studios (Studio 1 for CPU Data Prep, Studio 2 for GPU Training), store shared artifacts in **Lightning Drive** (e.g. `/teamspace/uploads/face_pgc` or `/teamspace/lightning_storage/face_pgc`) and point `FACE_PGC_DRIVE` at it. When `FACE_PGC_DRIVE` is unset, paths default to `../` (single-Studio layout).

```
$FACE_PGC_DRIVE/                      shared Lightning Drive (persists across both Studios)
  data/manifest_c23.csv               leak-free 25% train + 100% val/test manifest (2,300 videos)
  data/cache/c23/                     train/val/test .npy (uint8) + .csv     ~2.8 GB
  data/cache_sanity/c23/              ~10% sanity subset                     ~0.4 GB
  data/cache/c40_test/                optional
  pretrained_dino/dinov2-large/       downloaded once in Studio 1
  outputs/<pipeline>/seed<k>/         logs, checkpoints, scores, metrics (written by Studio 2)
```

> **Important (FUSE / memmap):** Lightning Drive paths like `/teamspace/uploads/...` are FUSE-mounted. Preprocess onto fast local disk (`/tmp/face_pgc_work`) in Studio 1 and copy the finished cache to `$FACE_PGC_DRIVE`, and in Studio 2 copy the ~2.8 GB cache to `/tmp/face_pgc_cache` (`export FACE_PGC_CACHE=/tmp/face_pgc_cache/c23`) so `np.memmap` runs at full NVMe speed while `outputs/` still write directly to `$FACE_PGC_DRIVE`.

## 0. Set up (once per Studio)
```bash
cd /teamspace/studios/this_studio
git clone <your-repo-url> Deep-Fake && cd Deep-Fake
pip install -r face_pgc/requirements.txt
pip install --no-deps facenet-pytorch==2.6.0
python -m pytest face_pgc/tests -q          # about 1 minute on CPU; should all pass
```
**Data rights:** FF++ requires agreeing to its terms of use. Make sure the Kaggle mirror you pick is one you're allowed to use.

## Phase A: Studio 1 — Data Prep (CPU machine, no GPU needed)
```bash
export FACE_PGC_DRIVE=/teamspace/uploads/face_pgc
mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json   # never commit this
mkdir -p "$FACE_PGC_DRIVE/data" "$FACE_PGC_DRIVE/pretrained_dino" /tmp/face_pgc_work

# A1: download DINOv2-Large once onto Lightning Drive
huggingface-cli download facebook/dinov2-large --local-dir "$FACE_PGC_DRIVE/pretrained_dino/dinov2-large"

# A2: list the mirror (no video downloads), check it, and build the leak-free manifest
# Default is 25% train (900/700/700 = 2,300 videos, ~2.8 GB cache). Pass --train-fraction 1.0 for 100% (3,600/700/700 = 5,000 videos, ~6.0 GB cache).
python -m face_pgc.scripts.verify_ffpp --dataset <owner/mirror> --train-fraction 0.25 \
    --splits-dir "$FACE_PGC_DRIVE/data/ffpp_splits" --out "$FACE_PGC_DRIVE/data/manifest_c23.csv"
#   If the listing fails, use --file-list paths.txt or --local-root <dir>. If the mirror has no c23
#   folders and you've confirmed from its description that it is C23, add --assume-compression.

# A3: download only the manifest's videos onto local scratch (re-run the same command to resume or retry)
python -m face_pgc.scripts.download_subset --dataset <owner/mirror> \
    --manifest "$FACE_PGC_DRIVE/data/manifest_c23.csv" --raw-root /tmp/face_pgc_work/raw_ffpp
#   Fastest for 100% (5,000 videos): download the full dataset archive once in one stream, then build manifest & preprocess directly:
#     kaggle datasets download <owner/mirror> -p /tmp/face_pgc_work --unzip
#     python -m face_pgc.scripts.verify_ffpp --local-root /tmp/face_pgc_work --assume-compression --train-fraction 1.0 \
#         --splits-dir "$FACE_PGC_DRIVE/data/ffpp_splits" --out "$FACE_PGC_DRIVE/data/manifest_c23.csv"
#   Or if kept zipped: download_subset --from-zip /tmp/face_pgc_work/ff-c23.zip ...

# A4: frames -> faces -> 1.3x crops -> local memmap cache (resumable; --workers auto parallelizes across CPU cores)
python -m face_pgc.scripts.preprocess_ffpp --manifest "$FACE_PGC_DRIVE/data/manifest_c23.csv" \
    --raw-root /tmp/face_pgc_work/raw_ffpp --out /tmp/face_pgc_work/cache/c23 --workers auto

# A5: verify cache, create ~10% sanity cache, copy caches to Lightning Drive, then free local raw videos
python -m face_pgc.scripts.verify_cache --cache /tmp/face_pgc_work/cache/c23
python -m face_pgc.scripts.subset_cache --src /tmp/face_pgc_work/cache/c23 --dst /tmp/face_pgc_work/cache_sanity/c23 --fraction 0.4
mkdir -p "$FACE_PGC_DRIVE/data/cache" "$FACE_PGC_DRIVE/data/cache_sanity"
cp -r /tmp/face_pgc_work/cache/c23 "$FACE_PGC_DRIVE/data/cache/"
cp -r /tmp/face_pgc_work/cache_sanity/c23 "$FACE_PGC_DRIVE/data/cache_sanity/"
rm -rf /tmp/face_pgc_work
# Now inspect preview_*.png in $FACE_PGC_DRIVE/data/cache/c23/ and STOP Studio 1 to save Data prep credits.
```
**Optional C40 robustness set (still in Studio 1):** test split only, reusing the C23 frames and boxes.
```bash
python -m face_pgc.scripts.verify_ffpp --dataset <owner/c40-mirror> --compression c40 --only-splits test \
    --splits-dir "$FACE_PGC_DRIVE/data/ffpp_splits" --out "$FACE_PGC_DRIVE/data/manifest_c40_test.csv"
python -m face_pgc.scripts.download_subset --dataset <owner/c40-mirror> \
    --manifest "$FACE_PGC_DRIVE/data/manifest_c40_test.csv" --raw-root /tmp/face_pgc_work/raw_ffpp_c40
python -m face_pgc.scripts.preprocess_ffpp --manifest "$FACE_PGC_DRIVE/data/manifest_c40_test.csv" \
    --raw-root /tmp/face_pgc_work/raw_ffpp_c40 --out /tmp/face_pgc_work/cache/c40_test \
    --splits test --reuse-from "$FACE_PGC_DRIVE/data/cache/c23"
cp -r /tmp/face_pgc_work/cache/c40_test "$FACE_PGC_DRIVE/data/cache/" && rm -rf /tmp/face_pgc_work
```

## Phase B: Studio 2 — Training (GPU machine: L4 / A10G / A100)
Clone `Deep-Fake` in Studio 2, install dependencies, and point at the shared Lightning Drive. Copy the ~2.8 GB cache to local `/tmp` once per session for full NVMe speed; checkpoints and outputs write directly back to `$FACE_PGC_DRIVE/outputs`.
```bash
export FACE_PGC_DRIVE=/teamspace/uploads/face_pgc
mkdir -p /tmp/face_pgc_cache
cp -r "$FACE_PGC_DRIVE/data/cache" "$FACE_PGC_DRIVE/data/cache_sanity" /tmp/face_pgc_cache/
export FACE_PGC_CACHE=/tmp/face_pgc_cache/cache/c23
export FACE_PGC_SANITY_CACHE=/tmp/face_pgc_cache/cache_sanity/c23
# Optional if C40 exists: export FACE_PGC_C40_CACHE=/tmp/face_pgc_cache/cache/c40_test
```

**B1. Sanity run** (measures speed and memory, and tests resuming):
```bash
for p in p3 p4; do python -m face_pgc.scripts.train --config sanity --set pipeline=$p name=sanity/$p; done
```
- Check `$FACE_PGC_DRIVE/outputs/sanity/*/seed0/timing.json` for `peak_mem_gb` and the batch time.
- To test resuming: kill a run with Ctrl+C or `kill`, then run the same command again. It continues from `last.pth`.
- If it runs out of memory, add `--set train.micro_batch=8` (P4: `train.micro_batch=1`). The effective batch stays 32 frames.
- If DINOv2-Large is too slow for the budget, switch **all** pipelines with `model.dino_variant=dinov2-base` (edit `configs/base.yaml`).

**B2. Price the queue before spending.** Set `budget.price_per_hour` in `face_pgc/queue.yaml` from the machine picker, then run:
```bash
python -m face_pgc.scripts.run_queue --estimate
```
If the total is over `credit_limit`, remove jobs from the bottom of the queue (they're in priority order).

**B3. Run the queue in the background.** It survives closing the browser:
```bash
mkdir -p "$FACE_PGC_DRIVE/outputs"
nohup python -m face_pgc.scripts.run_queue --c40 --shutdown > "$FACE_PGC_DRIVE/outputs/queue.log" 2>&1 &
tail -f "$FACE_PGC_DRIVE/outputs/queue.log"
```
- It skips finished jobs, resumes interrupted ones, and stops before the credit limit.
- `--shutdown` stops the machine at the end. Keep the Studio's auto-sleep turned on as a backup.

**B4. Results.** These read saved scores only; no model is re-run.
```bash
python -m face_pgc.scripts.report             # C23 test (uses $FACE_PGC_DRIVE/outputs)
python -m face_pgc.scripts.report --scores c40_test
python -m face_pgc.scripts.visualize --run-dir "$FACE_PGC_DRIVE/outputs/p3/seed0"
python -m face_pgc.scripts.visualize --run-dir "$FACE_PGC_DRIVE/outputs/p4/seed0"
```

## Scaling up later (25% -> 50% or 100%)
`select_pairs` uses deterministic prefix ordering (`25% ⊂ 50% ⊂ 100%`), so expanding later reuses the 25% cache without re-downloading or re-cropping existing videos:
```bash
# In Studio 1: build the 50% manifest, skip downloading cached videos, copy existing clips + process only new ones
python -m face_pgc.scripts.verify_ffpp --dataset <owner/mirror> --train-fraction 0.5 \
    --splits-dir "$FACE_PGC_DRIVE/data/ffpp_splits" --out "$FACE_PGC_DRIVE/data/manifest_c23_50pct.csv"
python -m face_pgc.scripts.download_subset --dataset <owner/mirror> \
    --manifest "$FACE_PGC_DRIVE/data/manifest_c23_50pct.csv" --raw-root /tmp/face_pgc_work/raw_ffpp \
    --reuse-cache "$FACE_PGC_DRIVE/data/cache/c23"
python -m face_pgc.scripts.preprocess_ffpp --manifest "$FACE_PGC_DRIVE/data/manifest_c23_50pct.csv" \
    --raw-root /tmp/face_pgc_work/raw_ffpp --out /tmp/face_pgc_work/cache/c23_50pct \
    --reuse-clips-from "$FACE_PGC_DRIVE/data/cache/c23"
#   Pass the same folder(s) to --reuse-clips-from as to --reuse-cache above. A reused cache must have been made
#   with the same --n-frames/--stride/--size/--scale/--min-conf (checked against its cache_meta.json).

# Still in Studio 1: check the new cache, copy it to Lightning Drive, free local space
python -m face_pgc.scripts.verify_cache --cache /tmp/face_pgc_work/cache/c23_50pct
cp -r /tmp/face_pgc_work/cache/c23_50pct "$FACE_PGC_DRIVE/data/cache/" && rm -rf /tmp/face_pgc_work

# In Studio 2: copy the 50% cache locally and POINT TRAINING AT IT (otherwise it reads the 25% cache)
cp -r "$FACE_PGC_DRIVE/data/cache/c23_50pct" /tmp/face_pgc_cache/cache/
export FACE_PGC_CACHE=/tmp/face_pgc_cache/cache/c23_50pct
# Train in a new outputs dir (fresh run, or warm-start from 25% best.pth with --init-from)
python -m face_pgc.scripts.train --config p3 --seed 0 --init-from "$FACE_PGC_DRIVE/outputs/p3/seed0/best.pth" \
    --set paths.outputs="$FACE_PGC_DRIVE/outputs_50pct"
```

## How stopping works
- **Early stopping:** stop when the class-balanced, video-level validation loss hasn't improved by 0.001 for 3 evaluations.
  - The best checkpoint is chosen on **validation AUC**. Test data is never used to choose anything.
  - Training loss isn't used, because it jumps around and keeps falling while the model overfits.
- **Divergence guard:** stop at once on a NaN or infinite loss, or when the loss moving average rises above 3× its lowest value. The run is marked `diverged` and is not retried.
- **Time budget:** `train.max_minutes` per run. A SIGTERM from an interruptible machine also stops the run cleanly, and the next run resumes it.

## What each run writes
| File | Contents |
|---|---|
| `config.json` | Resolved config, including GPU, precision, micro-batch, accumulation and git commit |
| `train.log` | Full training log |
| `STATUS` | `running`, `done`, `stopped`, `diverged` or `failed` |
| `last.pth` / `best.pth` | Trainable weights only, a few MB each; loaded with `weights_only=True` |
| `val_scores_epoch*.csv` | Per-video validation scores after each epoch |
| `timing.json` | Speed and peak memory measurements |
| `test_scores.csv`, `test_metrics.json` | Test results at the threshold chosen on validation, and at 0.5 |
| `TEST_DONE` | Marker that stops the test set being re-scored by accident |

## Baselines (Xception, FTCN)
`python -m face_pgc.scripts.export_deepfakebench --cache "$FACE_PGC_DRIVE/data/cache/c23" --out "$FACE_PGC_DRIVE/data/deepfakebench"` exports our exact crops and splits.

Read the notes at the top of that script **before** training in DeepfakeBench:
- Check its JSON layout against what DeepfakeBench's own `rearrange.py` produces.
- Set its frame count to 8, and record the input size you used.
- FTCN expects 16-frame clips: either change it to 8, or re-export 16 frames for FTCN only, and say which in the results.
