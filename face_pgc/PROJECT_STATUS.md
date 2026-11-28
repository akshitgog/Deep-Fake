# Face-PGC: project status and context

*Last updated: 2026-11-27. Code is on branch `face-pgc-experiment-1` (commit `b386cf1`). It is committed locally but not yet pushed: see [Open items](#open-items).*

This file explains what the project is, why it is built the way it is, what has been built and tested, and what is still unproven. For the step-by-step commands, see [README.md](README.md).

---

## 1. What the project is

**Starting point:** *PGC: Peak-Guided Calibration for Generalizable AI-Generated Image Detection* (Zhou et al., ICML 2026). The paper and its official code are in this repo: the PDF at the root, and the code in `PGC/`.

**The paper's idea in one paragraph:** a realistic main subject can hide small generation artifacts in a global image representation. PGC reads each image two ways:
- **RGB:** DINOv2 with LoRA (a small set of added trainable weights).
- **Residual:** a small CNN on what changes when pixels are converted to YCbCr, rounded and converted back.

Each stream scores local patches. A log-sum-exp "peak" pooling step gives the highest scores the most weight. The pooled local score is then added to the global classifier's score: `y = Z_global + Z_res + λ·Z_rgb`.

**This project (Face-PGC)** adapts that idea from AI-generated images to **face-manipulation deepfakes**, and adds a **temporal** extension for video. Neither adaptation was evaluated in the PGC paper; both are this project's own research contribution.

**Central research question:** does peak-guided calibration actually improve deepfake detection, especially across datasets, or does it only learn dataset-specific artifacts?

## 2. Experiment 1 design

**Data**
- FaceForensics++ (FF++), C23 compression.
- Four manipulation methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures.

| Split | Pairs | Videos |
|---|---|---|
| Train | 90 of 360 official pairs (25%) | 900 (180 real, 720 fake) |
| Validation | all 70 | 700 |
| Test | all 70 | 700 |

- 8 ordered frames per video, each an expanded 1.3× face crop at 224×224.

**Models compared**

| Pipeline | Model | What it tests |
|---|---|---|
| P1 | DINOv2 global features only | Baseline |
| P2 | P1 plus the residual stream | Δres = P2 − P1 |
| P3 | P2 plus the PGC module (the full PGC model) | ΔPGC = P3 − P2 |
| P3-mean | P3 with mean pooling instead of peak pooling | Δpeak = P3 − P3-mean. Separates peak pooling from simply adding scoring heads, a gap in the paper's own ablation |
| P4 | P3 per frame, plus a 2-layer temporal Transformer | Δtemporal = P4 − P3 |
| Xception, FTCN | Established detectors, via DeepfakeBench | External baselines |

**Evaluation**
- **Video-level scores:** P1–P3 average the 8 frame scores; P4 uses its own clip score.
- **Metrics:** AUC, AP, accuracy, balanced accuracy, F1 and EER. Results are also broken down per method, and real versus fake accuracy is reported.
- **Threshold:** chosen on validation, then applied to test.
- **Statistics:** 95% confidence intervals from resampling whole pairs, paired comparisons between models, and 3 seeds (0, 1, 2) for the final table.
- **Robustness:** C40, the more compressed version, scored without retraining.

**Settings carried over from the paper:** DINOv2-Large, LoRA rank 8 and α 1, AdamW, learning rate 5e-5, τ = 0.5. All are configurable in `configs/base.yaml`.

## 3. Constraints that shaped the design

| Constraint | Consequence in the code |
|---|---|
| **Lightning AI Studio, 2 Studios + Lightning Drive** | Studio 1 (CPU Data Prep) downloads and preprocesses on local scratch, then stores the shared ~2.8 GB cache and `pretrained_dino` in Lightning Drive (`FACE_PGC_DRIVE`). Studio 2 (GPU Training) copies the cache locally for fast `mmap` I/O and writes `outputs/` back to Lightning Drive. |
| **The GPU type isn't fixed** (T4, L4, A10G or A100) | Precision is chosen automatically (bf16, or fp16 on a T4), gradient checkpointing turns on below 40 GB, and the micro-batch adapts while the effective batch stays 32 frames. |
| **The dataset is huge & expandable** | Only the 2,300 needed videos (25% train + 100% val/test) are downloaded and converted into a ~2.8 GB cache. `select_pairs` guarantees strict nesting (`25% ⊂ 50% ⊂ 100%`), and `--reuse-cache` / `--reuse-clips-from` let you scale up later without redoing the 25% work. |
| **Shared steps must run only once** | Downloading, decoding, face detection and cropping happen once per project. The sanity set is cut from the main cache. DINOv2 features can't be cached, because LoRA changes them during training. |
| **The code logic must follow PGC** | Kept from PGC: the `train.py` loop, the `PGCTrainer` step logic (label smoothing, accumulation, clipping), the transform chain, the forward pass and the initializations. Derived files carry headers listing what changed (Apache-2.0; see `NOTICE`). |

## 4. Current status

The face_pgc/ package is built, and all 34 tests pass on CPU. The tests use a tiny randomly initialized DINOv2 and synthetic data, so nothing has run on a GPU, on real FF++ videos or against the Kaggle API yet. The code is committed on branch `face-pgc-experiment-1`. The push to GitHub was refused (see [Open items](#open-items)).

### Data handling (large dataset, nothing through your laptop)
1. **List without downloading.** `scripts/verify_ffpp.py` reads the Kaggle mirror's file list and builds the manifest from the official pair splits.
   - Splitting by pair means an identity can never appear in both train and test.
   - Run against the real split files, it gives exactly **900 / 700 / 700** videos (train / val / test) and excludes FaceShifter.
2. **Download only what's needed.** `scripts/download_subset.py` fetches just those 2,300 videos, one file at a time, with retries. Re-running it skips finished files, and `--reuse-cache` skips videos already in an existing cache when scaling up later.
3. **Preprocess once, on a CPU machine.** `scripts/preprocess_ffpp.py` takes 8 frames per video, detects and tracks the face, uses one fixed 1.3× crop per clip, and writes everything to a ~2.8 GB cache. It resumes if interrupted, and `--reuse-clips-from` copies existing clips when expanding from 25% to 50%/100%.
   - After `scripts/verify_cache.py` checks the cache and writes preview images, the raw videos can be deleted.
4. **The 10% sanity set** is cut from that cache by `scripts/subset_cache.py`, so nothing is downloaded or processed twice.

### Training in batches
- `scripts/train.py` follows PGC's training loop and step logic.
- Batches are read from the cache on disk. Every pipeline uses an effective batch of 32 frames on any GPU, using gradient accumulation on smaller GPUs.
- A checkpoint is saved every epoch, and an interrupted run continues from it.
- `scripts/run_queue.py` runs the jobs in the background in priority order. It skips finished jobs and stops before your credit limit. `--estimate` prices the whole queue before you spend anything.

### When loss goes up (`engine/early_stop.py`)
- **Early stopping:** stops when validation loss hasn't improved for 3 evaluations, and keeps the best checkpoint chosen on validation AUC.
- **Divergence guard:** stops at once on a NaN loss, or if the loss climbs to 3× its lowest value.
- **Time limit:** each run has a maximum time, and a spot-machine shutdown also stops it cleanly.

### Bugs found and fixed during the build
- **PGC's LoRA bug:** PGC's LoRA settings never reach the attention layers. The fixed names match all 6 layer types, and a test checks it.
- **PGC's learning-rate bug:** the schedule is now counted in weight updates, and a test checks it.
- **Extending runs:** a finished run couldn't be continued with more epochs.
- **Queue estimate:** pipelines with no timing measurement of their own got no estimate.
- **`.gitignore`:** a pattern would have hidden the `face_pgc/data/` code folder from git.

### What hasn't been run yet
- **Kaggle commands:** the code that lists the mirror's files in pages guesses the CLI's output format. If listing fails, `--file-list` or `--local-root` work instead.
- **Face detection on real faces:** the detector runs, but has only been tried on random noise.
- **DeepfakeBench export:** its JSON format is only partly confirmed, so check it before training Xception. FTCN needs 16-frame clips (we have 8).
- **Real speed and memory:** that's what the sanity run measures on the Studio.
- **Library versions:** tests ran on PyTorch 2.6, because 2.5 has no build for Python 3.13. On the Studio, use its preinstalled PyTorch and install `facenet-pytorch` with `--no-deps`.

### Before you start
- Make sure the Kaggle mirror is one you're allowed to use under FF++'s terms.
- Set `price_per_hour` in `queue.yaml` from the Studio's machine picker before running `--estimate`.

## 5. Findings from the review of the original PGC

These come from reading the paper and the code in `PGC/`. They explain several design choices above.

1. **The residual can detect file history instead of AI generation.**
   - A test on synthetic images separated "compressed earlier" from "never compressed" images with **100%** accuracy for JPEG and **92.5%** for WebP, even after both were saved as PNG.
   - CommGen15's real images are all from COCO, which is JPEG, while its fakes come in mixed formats. So the paper's CommGen15 gains may partly reflect compression history.
   - **In FF++ C23 this matters less**, because real and fake videos share the same compression. The C40 test still checks it directly.
2. **LoRA targets:** in the released code, attention layers never got LoRA, and DINOv2-Giant got none at all. Fixed here.
3. **The best checkpoint was chosen on the test set** in the released code. Here, every choice is made on validation only.
4. **Learning-rate schedule** was counted in batches, not weight updates. Fixed here.
5. **Unsafe checkpoint loading** (`torch.load` without `weights_only`). Fixed here.

## 6. Credit plan (34 credits)
- **Phase A** (data) runs on a CPU machine.
- **Sanity run:** one epoch of P3 and P4 on the 10% cache measures speed and memory. `run_queue.py --estimate` then prices the full queue.
- **Queue priority** (`queue.yaml`):
  1. P1, P2, P3 and P3-mean, seed 0.
  2. P4, seed 0.
  3. Seeds 1 and 2 for P2 and P3.
  4. The rest.
  - Xception, and FTCN if budget allows, run separately in DeepfakeBench.
- **Reserve:** the credit limit is set to 25.5, keeping about 25% back.
- **If the estimate is too high:** switch all pipelines to DINOv2-Base, then cut to at most 6 epochs.

## 7. Where things are

| Path | Contents |
|---|---|
| `models/pgc_core/` | Modules copied from PGC: residual extractor, residual CNN, PGC module (plus mean pooling and score maps), LoRA |
| `models/backbone.py`, `pipelines.py`, `temporal.py` | DINOv2 + LoRA with corrected targets; P1–P3 and P3-mean; P4 |
| `data/` | FF++ indexing and pair splits, preprocessing, cache reader, datasets, balanced sampler, transforms |
| `engine/` | Trainer (PGC step logic), evaluation, checkpoints, stopping rules |
| `scripts/` | `verify_ffpp`, `download_subset`, `preprocess_ffpp`, `verify_cache`, `subset_cache`, `train`, `run_queue`, `evaluate`, `report`, `visualize`, `export_deepfakebench` |
| `configs/` | `base.yaml` plus one small file per pipeline, and `sanity.yaml` |
| `queue.yaml` | Job order, price per hour and credit limit |
| `tests/` | 34 CPU tests: `python -m pytest face_pgc/tests -q` |

## 8. Open items
1. **Push the branch.** GitHub refused it, because this computer is signed in as `gaurangp22`, which has no write access to `HimalSah7/Deep-Fake`. Either the repo owner adds that account as a collaborator, or push as the owner, or push to a repo you own. Then clone on the Studio with `git clone -b face-pgc-experiment-1 <repo-url> Deep-Fake`.
2. **Phase A on the Studio:** list, download, preprocess, check the cache.
3. **Sanity run, then `--estimate`,** before starting the main queue.
4. **Check the DeepfakeBench export** before running the baselines.
5. **Experiment 2 (later):** DF40 for generalization to unseen manipulation methods. Keep its test data out of every Experiment 1 decision.
