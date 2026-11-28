# Experiment 1 results (test, video level)

| Model | seeds | auc | ap | acc | balanced_acc | f1 | eer | AUC 95% CI (seed 0) |
|---|---|---|---|---|---|---|---|---|
| p1 | 1 | 0.9890 ± 0.0000 | 0.9974 ± 0.0000 | 0.9514 ± 0.0000 | 0.9482 ± 0.0000 | 0.9691 ± 0.0000 | 0.0464 ± 0.0000 | [0.9830, 0.9944] |
| p2 | 1 | 0.9892 ± 0.0000 | 0.9975 ± 0.0000 | 0.9629 ± 0.0000 | 0.9688 ± 0.0000 | 0.9764 ± 0.0000 | 0.0411 ± 0.0000 | [0.9830, 0.9946] |
| p3 | 1 | 0.9861 ± 0.0000 | 0.9967 ± 0.0000 | 0.9557 ± 0.0000 | 0.9616 ± 0.0000 | 0.9717 ± 0.0000 | 0.0429 ± 0.0000 | [0.9792, 0.9925] |
| p4 | 1 | 0.9671 ± 0.0000 | 0.9896 ± 0.0000 | 0.9500 ± 0.0000 | 0.9313 ± 0.0000 | 0.9686 ± 0.0000 | 0.0643 ± 0.0000 | [0.9476, 0.9837] |

## Paired AUC differences (same test videos, pairs resampled together)

| Comparison | seed | ΔAUC | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Δres (p2 − p1) | 0 | +0.0002 | [-0.0019, +0.0023] | 0.867 |
| ΔPGC (p3 − p2) | 0 | -0.0031 | [-0.0075, +0.0009] | 0.139 |
| Δtemporal (p4 − p3) | 0 | -0.0190 | [-0.0358, -0.0058] | 0.002 |

Thresholded metrics use the threshold chosen on validation for each run.
A difference is only meaningful if its CI excludes 0 and it has the same sign across seeds.
