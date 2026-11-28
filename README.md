# Face-PGC: Generalizable Deepfake Detection via Peak-Guided Local Forensic Evidence

**Authors:** Akshit Jain, Himal Sah *(School of Artificial Intelligence, Galgotias University, Greater Noida, India)*  
**Project Guide:** Priyanka  

Face-PGC adapts *Peak-Guided Calibration* (**PGC**, Zhou et al., ICML 2026) from generic AI-generated image detection to facial deepfake forensics, and extends it with a clip-level **Temporal Transformer** over multi-frame face sequences.

---

## Documentation & Reports

- **[Project Report (`Report.pdf`)](Report.pdf)** — Plain-English summary of what we built, full experimental results (FF++ C23 and DF40 zero-shot), diagnostic takeaways, and next steps (including DF40 multi-family training).
- **[Updated Methodology (`Methodology_Updated.pdf`)](Methodology_Updated.pdf)** — Plain-English overview of the implemented 4-stage architecture, preprocessing, training strategy, and execution roadmap.
- **[Detailed Metrics Report (`report.md`)](report.md)** — Full hyperparameter sweep ledger, per-method FF++ metrics, paired bootstrap statistics (`report/report_test.md`), and per-subset DF40 metrics.

---

## Architecture (`Face-PGC`)

Face-PGC uses a 4-stage ablation ladder (**P1 → P4**) built on a shared `dinov2-large` backbone with rank-8 LoRA adapters. Each stage adds one component so its exact effect can be measured cleanly:

```text
                     +------------------------------------------+
                     |           Input Face Clip / Frame        |
                     |  8 ordered frames, 1.3x steady face box  |
                     |             224 x 224 RGB                |
                     +--------------------+---------------------+
                                          |
                 +------------------------+------------------------+
                 |                                                 |
                 v                                                 v
+----------------------------------+             +----------------------------------+
|         RGB Stream (P1)          |             |      Residual Stream (P2+)       |
|  DINOv2-Large + LoRA (r=8, a=1)  |             |  BT.601 YCbCr Quant. Residual    |
|  - CLS token (1024-D)            |             |  3x Conv 3x3 (stride 2)          |
|  - 256 patch tokens (16 x 16)    |             |  -> Residual map (256 x 28 x 28) |
+----------------+-----------------+             +----------------+-----------------+
                 |         |                               |      |
                 |         | (P3: 256 patch scores)        |      | (P3: 784 patch scores)
                 |         +---------------+---------------+      |
                 |                         v                      |
                 |         +-------------------------------+      |
                 |         |  Peak-Guided Calibration      |      |
                 |         |  (PGCM, P3)                   |      |
                 |         |  Log-Sum-Exp pooling (tau=.5) |      |
                 |         |  z_local = Z_res + lam*Z_rgb  |      |
                 |         +---------------+---------------+      |
                 |                         |                      |
                 v                         |                      v
+----------------------------------+       |     +----------------------------------+
|      Global Classifier Head      |<------+-----|    AvgPool (256-D) [P2 & P3]     |
|   L2-Norm + Linear -> z_global   |       |     +----------------------------------+
+----------------+-----------------+       |
                 |                         |
                 +------------+------------+
                              |
                              v
                 +-------------------------+
                 |  Frame Decision (P1-P3) |
                 |  z_frame = z_global     |
                 |          + z_local      |
                 |  (averaged over 8 fr.)  |
                 +------------+------------+
                              |
                              v  [P4 only]
                 +-------------------------+
                 |  Temporal Transformer   |
                 |  2-layer Encoder (8 hd) |
                 |  over 8 ordered frames  |
                 +------------+------------+
                              |
                              v
                 +-------------------------+
                 |    Video Prediction     |
                 |  y_clip = mean(z_frame) |
                 |         + Z_temporal    |
                 +-------------------------+
```

| Pipeline | Architecture Components | Input | Total Params | Trainable Params |
| :--- | :--- | :--- | :---: | :---: |
| **P1** | `DINOv2-Large` + LoRA (144 attention/MLP layers) + L2-norm Global CLS head | Single frame | 307.91M | 3.54M (1.15%) |
| **P2** | P1 + BT.601 YCbCr Residual CNN (`3→64→128→256`, stride 8) concatenated to global head | Single frame | 308.28M | 3.91M (1.27%) |
| **P3** | P2 + PGCM patch score heads (`16×16` RGB + `28×28` Residual) with LSE peak pooling (`τ=0.5`) | Single frame | 308.28M | 3.91M (1.27%) |
| **P4** | P3 + 2-layer pre-norm Temporal Transformer (`d_model=512`, `8` heads) with zero-init residual head | 8-frame clip | 315.25M | 10.88M (3.45%) |

---

## What We Built & Fixed

1. **PGC Code Audit & Bug Fixes (`face_pgc/`):**
   - **LoRA Attention Wrapping:** Fixed target module names for Hugging Face `Dinov2Model` so all attention (`query`, `key`, `value`, `output.dense`) and MLP (`fc1`, `fc2`) linear layers receive rank-8 LoRA adapters (144 layers total in `dinov2-large`).
   - **Optimizer-Step LR Scheduling:** Fixed cosine learning-rate decay to step per optimizer update instead of per micro-batch.
   - **Validation-Only Selection:** Enforced strict isolation so checkpoints and operating thresholds are selected solely on validation videos, never on test or OOD sets.
   - **Leak-Free Preprocessing:** Split FaceForensics++ (FF++ C23) strictly by official identity pairs (`3,600` train / `700` val / `700` test videos = `5,000` videos, `40,000` aligned `224×224` face crops with `1.3×` steady median bounding boxes and 100% face detection success).
2. **Controlled 4-Stage Ablation Ladder:**
   - **P1 (`Model 1`):** `dinov2-large` + LoRA global CLS classifier.
   - **P2 (`Model 2`):** P1 + BT.601 YCbCr quantization residual CNN stream (global concatenation).
   - **P3 (`Model 3`):** P2 + Peak-Guided Calibration Module (PGCM, log-sum-exp peak pooling with `τ = 0.5`). *(A `p3_mean` control config is also implemented in code.)*
   - **P4 (`Model 4`):** P3 + 2-layer Temporal Transformer over `8` ordered clip frames (`ClipTrainTransform` consistent augmentations).
3. **Zero-Shot DF40 Evaluation Pipeline (`face_pgc/scripts/evaluate_df40.py`):**
   - Evaluates trained FF++ checkpoints zero-shot across 12 DF40 OOD subsets (`11,689` items, `195,357` raw frames) with deduplicated shared Celeb-DF reals and length-bucketed clip batching for P4.
   - Verified with **51 passing CPU unit tests** (`pytest face_pgc/tests -q`).

---

## Summary of Experimental Results

### 1. In-Distribution FF++ C23 Test Set (700 Videos, Seed 0)

| Model | Val AUC | Test AUC (95% CI) | Test Acc (@val / @0.5) | Test Bal. Acc (@val / @0.5) | Test F1 (@val) | Test EER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1** (DINOv2 CLS) | 0.9901 | 0.9890 [0.9830, 0.9944] | 0.9514 / 0.9500 | 0.9482 / 0.9420 | 0.9691 | 0.0464 |
| **P2** (+ Residual CNN) | **0.9928** | **0.9892** [0.9830, 0.9946] | **0.9629 / 0.9629** | **0.9688 / 0.9688** | **0.9764** | **0.0411** |
| **P3** (+ PGCM, τ=0.5) | 0.9891 | 0.9861 [0.9792, 0.9925] | 0.9557 / 0.9557 | 0.9616 / 0.9482 | 0.9717 | 0.0429 |
| **P4** (+ Temporal) | 0.9788 | 0.9671 [0.9476, 0.9837] | 0.9500 / 0.9514 | 0.9313 / 0.9295 | 0.9686 | 0.0643 |

### 2. Zero-Shot DF40 OOD Evaluation (12 Subsets, Trained Only on FF++ C23)

| DF40 Forgery Family | Subsets | P1 AUC | P2 AUC | P3 AUC | P4 AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Face-Swapping (FS)** | 5 | 0.9351 | **0.9352** | 0.9155 | 0.8800 |
| **Face-Reenactment (FR)** | 4 | **0.6461** | 0.6140 | 0.6022 | 0.6437 |
| **Entire Face Synthesis / Editing (EFS/FE)** | 3 | 0.5911 | 0.5567 | 0.4950 | **0.6378** |
| **Overall DF40 Macro Mean** | **12** | **0.7528** | 0.7335 | 0.7059 | 0.7407 |

**Key Takeaways:**
- **P2** wins in-distribution across FF++ C23 (`96.29%` Accuracy, `96.88%` Balanced Accuracy) and leads unseen Face-Swapping (`0.9352` macro AUC; `0.9895` on `faceswap_cdf`, `0.9606` on `simswap_cdf`).
- **P4** overfits on 3,600 FF++ training clips (`Δtemporal = -0.0190, p = 0.002`), though it partially lifts unseen EFS/FE scores (`0.6378` vs. `0.4950` for P3).
- Models trained exclusively on FF++ struggle on unseen **Face-Reenactment** (`sadtalker_cdf`) and **Entire Face Synthesis / Face Editing** (`whichisreal`, `CollabDiff`), motivating multi-family training directly on **DF40**.

---

## Repository Structure

```text
Deep-Fake/
├── README.md                  # Project overview and results summary
├── Report.pdf                 # Plain-English experimental report & improvement roadmap
├── Methodology_Updated.pdf    # Plain-English architecture & plan
├── report.md                  # Full FF++ & DF40 evaluation tables
├── report/                    # Generated test metrics & sweep ledger (CSV, JSON, MD)
├── json/                      # 12 DF40 evaluation manifest JSONs
├── face_pgc/                  # Core Face-PGC codebase
│   ├── configs/               # YAML configs (base, p1, p2, p3, p3_mean, p4, sanity)
│   ├── data/                  # Leak-free FF++ indexing, MTCNN clip preprocessing, transforms
│   ├── engine/                # Training loop, early stopping, divergence guard, evaluation
│   ├── models/                # DINOv2+LoRA backbone, P1-P3 pipelines, PGCM, TemporalPGC
│   ├── scripts/               # Train, run_queue, evaluate, evaluate_df40, report, visualize
│   └── tests/                 # 51 CPU unit tests
└── PGC/                       # Original upstream PGC reference code
```

---

## Quick Start

```bash
# Run CPU unit tests
python -m pytest face_pgc/tests -q

# Train a pipeline (after building FF++ cache via face_pgc/README.md)
python -m face_pgc.scripts.train --config p2 --seed 0

# Evaluate FF++ test set and DF40 zero-shot OOD benchmark
python -m face_pgc.scripts.evaluate --run-dir ../outputs/p2/seed0
python -m face_pgc.scripts.evaluate_df40 --run-dir ../outputs/p2/seed0
```

---

## Next Steps for Improvement

1. **Train on DF40 Multi-Family Data:** Incorporate DF40 FF++-domain Face-Reenactment, Entire Face Synthesis, and Face Editing sets with balanced family sampling while keeping Celeb-DF and unknown generators strictly as held-out test sets.
2. **Compression-Resilient Residual Features:** Augment BT.601 quantization residuals with SRM/DCT spectral filters and JPEG/H.264 compression augmentation.
3. **Improved Temporal Adaptation (`P4`):** Use denser/overlapping frame sampling (`16+` frames) with frozen or low-LR spatial weights to prevent temporal overfitting.
4. **Complete Remaining Baselines:** Run `p3_mean`, multi-seed (`1, 2`) variance checks, FF++ C40 compression tests, and DeepfakeBench baselines (`Xception`, `FTCN`).
