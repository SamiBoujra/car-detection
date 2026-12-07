# Phase 2 results

All accuracies in % on the test set; latency = estimated end-to-end ms per image (sum of Phase 1 stage medians). Temperatures, weights and thresholds fitted on validation.

| system | top-1 full | top-1 clean | top-5 | macro F1 | brand | NLL | ECE | vs A (full) [95 % CI] | McNemar p | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| A YOLO11s | 92.45 | 92.73 | 98.84 | 92.29 | 96.89 | 0.292 | 1.74 | - | - | 10.1 |
| B ViT-B/16 384 | 91.41 | 91.75 | 98.79 | 91.30 | 97.00 | 0.347 | 1.98 | -1.04 [-1.61, -0.45] | 0.00076 | 18.9 |
| C yolo tight | 92.42 | 92.74 | 98.94 | 92.32 | 97.44 | 0.305 | 1.71 | -0.03 [-0.60, +0.55] | 0.97 | 24.9 |
| C yolo m10 | 92.35 | 92.67 | 99.04 | 92.25 | 97.49 | 0.310 | 1.58 | -0.10 [-0.69, +0.48] | 0.77 | 24.9 |
| C yolo m20 | 92.14 | 92.46 | 98.96 | 92.00 | 97.41 | 0.316 | 1.72 | -0.31 [-0.86, +0.25] | 0.31 | 24.9 |
| C yolo letterbox_m10 | 90.77 | 91.09 | 98.66 | 90.65 | 96.49 | 0.367 | 2.03 | -1.68 [-2.26, -1.09] | 1.3e-07 | 25.9 |
| C yolo mask_m10 | 91.54 | 91.87 | 98.76 | 91.40 | 97.12 | 0.333 | 1.66 | -0.91 [-1.52, -0.33] | 0.0028 | 25.2 |
| C gt tight (oracle) | 92.36 | 92.67 | 98.92 | 92.25 | 97.44 | 0.303 | 1.64 | -0.09 [-0.66, +0.48] | 0.8 | - |
| C gt m10 (oracle) | 92.36 | 92.69 | 98.96 | 92.23 | 97.50 | 0.307 | 1.77 | -0.09 [-0.65, +0.50] | 0.8 | - |
| C gt m20 (oracle) | 91.95 | 92.27 | 98.89 | 91.83 | 97.41 | 0.318 | 1.51 | -0.50 [-1.07, +0.06] | 0.1 | - |
| C gt letterbox_m10 (oracle) | 90.69 | 91.00 | 98.62 | 90.56 | 96.58 | 0.363 | 1.98 | -1.76 [-2.38, -1.15] | 2.7e-08 | - |
| C gt mask_m10 (oracle) | 91.50 | 91.83 | 98.85 | 91.37 | 97.09 | 0.332 | 1.76 | -0.95 [-1.57, -0.38] | 0.0019 | - |
| D linear A+B | 93.17 | 93.47 | 99.25 | 93.03 | 97.45 | 0.247 | 1.44 | +0.73 [+0.49, +0.97] | 4.3e-09 | 28.9 |
| D log-linear A+B | 94.21 | 94.55 | 99.39 | 94.06 | 98.20 | 0.224 | 1.59 | +1.76 [+1.41, +2.14] | 8.7e-21 | 28.9 |
| D entropy selection | 93.47 | 93.81 | 98.99 | 93.33 | 97.85 | 0.289 | 3.18 | +1.03 [+0.64, +1.41] | 2.1e-07 | 28.9 |
| D confidence selection | 93.73 | 94.06 | 99.01 | 93.58 | 97.91 | 0.288 | 3.06 | +1.27 [+0.90, +1.66] | 2.9e-11 | 28.9 |
| D log-linear A+C yolo tight | 94.34 | 94.65 | 99.40 | 94.22 | 98.36 | 0.216 | 1.37 | +1.89 [+1.49, +2.29] | 7.1e-21 | 24.9 |
| E adaptive (small margin) | 94.04 | 94.37 | 99.29 | 93.88 | 98.05 | 0.246 | 1.56 | +1.59 [+1.25, +1.94] | 1.9e-19 | 12.0 |

Best C on validation NLL: **C yolo tight**. Fusion parameters (val): D linear A+B: w_yolo = 0.660; D log-linear A+B: w_yolo = 0.560, T_D = 0.966; D log-linear A+C yolo tight: w_yolo = 0.500, T_D = 0.967

## Agreement (YOLO vs ViT, test)

- agreement rate: 91.05 %
- accuracy when agree: 96.88 %
- yolo accuracy when disagree: 47.35 %
- vit accuracy when disagree: 35.75 %
- fusion accuracy when disagree: 67.04 %
- both wrong same class: 227
- auroc disagreement detects yolo error: 0.789
- auroc disagreement detects vit error: 0.817
- auroc yolo low confidence detects yolo error: 0.905
- auroc vit low confidence detects vit error: 0.858
- oracle A or B: 95.65 %
- oracle A or B or bestC: 96.33 %
- note: oracle = an upper bound that needs the true label to pick the model; not an achievable system

## Adaptive inference (E)

Target: validation accuracy >= 94.24 % (always-fuse minus 0.25 pt). Signal chosen on validation AUROC: small margin

| signal | AUROC val | AUROC test | ViT share val | ViT share test | top-1 val | top-1 test |
|---|---:|---:|---:|---:|---:|---:|
| low confidence | 0.915 | 0.905 | 8.07 | 9.04 | 94.24 | 93.90 |
| small margin | 0.917 | 0.907 | 8.56 | 10.22 | 94.40 | 94.04 |
| boxes >= 0.25 | 0.549 | 0.521 | 99.09 | 98.98 | 94.32 | 93.80 |

## Failure taxonomy (test errors)

| system | errors | badge twin | label conflict (duplicated photo) | no prediction | of which YOLO box IoU < 0.5 | other brand | same brand, other model | same model, other version |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A YOLO11s | 604 | 48 | 25 | 2 | 0 | 198 | 182 | 149 |
| B ViT-B/16 384 | 687 | 36 | 30 | 0 | 0 | 203 | 229 | 189 |
| C yolo tight | 606 | 32 | 28 | 0 | 3 | 172 | 193 | 181 |
| D log-linear A+B | 463 | 42 | 29 | 0 | 0 | 101 | 150 | 141 |
