# Phase 1 results

Test images: full = 8000, clean = 7959 (without photos duplicated in train/val/test). All numbers in %, except NLL, Brier and T.


## Classification, full test set

| model | top-1 [95 % CI] | top-3 | top-5 | balanced acc. | macro F1 [95 % CI] | weighted F1 | brand | no prediction |
|---|---|---:|---:|---:|---|---:|---:|---:|
| YOLO11s | 92.45 [91.85, 93.01] | 98.12 | 98.84 | 92.31 | 92.29 [91.65, 92.77] | 92.40 | 96.89 | 2 |
| ViT-B/16 384 | 91.41 [90.78, 92.01] | 98.01 | 98.79 | 91.30 | 91.30 [90.60, 91.79] | 91.42 | 97.00 | 0 |
| ViT-B/16 224 | 85.94 [85.16, 86.68] | 94.95 | 96.53 | 85.89 | 85.90 [85.00, 86.51] | 85.93 | 92.46 | 0 |

## Classification, clean test set

| model | top-1 [95 % CI] | top-3 | top-5 | balanced acc. | macro F1 [95 % CI] | weighted F1 | brand | no prediction |
|---|---|---:|---:|---:|---|---:|---:|---:|
| YOLO11s | 92.73 [92.13, 93.28] | 98.13 | 98.84 | 92.52 | 92.50 [91.86, 92.98] | 92.68 | 96.88 | 2 |
| ViT-B/16 384 | 91.75 [91.12, 92.33] | 98.04 | 98.81 | 91.57 | 91.57 [90.88, 92.05] | 91.75 | 97.00 | 0 |
| ViT-B/16 224 | 86.25 [85.48, 86.99] | 95.04 | 96.57 | 86.16 | 86.16 [85.28, 86.77] | 86.25 | 92.46 | 0 |

## Calibration, full test set

| model | T (val) | NLL (T=1) | NLL (T) | Brier (T=1) | Brier (T) | ECE (T=1) | ECE (T) | mean conf. (T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 1.596 | 0.375 | 0.292 | 0.1281 | 0.1160 | 5.39 | 1.74 | 94.18 |
| ViT-B/16 384 | 0.566 | 0.617 | 0.347 | 0.2158 | 0.1350 | 23.45 | 1.98 | 91.87 |
| ViT-B/16 224 | 0.572 | 0.980 | 0.610 | 0.3221 | 0.2120 | 28.51 | 3.49 | 86.59 |

YOLO raw box score used as confidence: ECE 2.51 %.

## Paired comparisons (top-1)

| pair | test set | difference [95 % bootstrap CI] | only A right | only B right | McNemar exact p |
|---|---|---|---:|---:|---:|
| YOLO11s vs ViT-B/16 384 | full | +1.04 [+0.44, +1.64] | 339 | 256 | 0.00076 |
| YOLO11s vs ViT-B/16 384 | clean | +0.98 [+0.39, +1.57] | 333 | 255 | 0.0015 |
| ViT-B/16 384 vs ViT-B/16 224 | full | +5.47 [+4.81, +6.12] | 599 | 161 | 4.4e-60 |
| ViT-B/16 384 vs ViT-B/16 224 | clean | +5.49 [+4.82, +6.16] | 598 | 161 | 6.9e-60 |

Oracle model selection (YOLO or ViT-384, whichever is right): 95.65 %. upper bound: needs the true label to pick the model; not an achievable ensemble.

## YOLO: detections per image

- images without box: 2
- images with more than 1 box score ge 0.001: 1890
- images with more than 1 box score ge 0.25: 268
- images without box score ge 0.25: 82
- top1 on images with several boxes ge 0.25: 63.81 %
- pre nms top anchor equals predict top box: 8000

## Per-image times recorded during export (ms, median / P95)

| model | stage | median | P95 | SD |
|---|---|---:|---:|---:|
| YOLO11s | load | 1.06 | 6.92 | 4.02 |
| YOLO11s | pre | 0.81 | 2.08 | 0.78 |
| YOLO11s | fwd | 7.61 | 14.83 | 2.67 |
| YOLO11s | post | 0.84 | 1.79 | 0.31 |
| ViT-B/16 384 | load | 2.72 | 12.52 | 6.57 |
| ViT-B/16 384 | pre | 2.83 | 7.76 | 2.96 |
| ViT-B/16 384 | fwd | 17.42 | 20.29 | 5.03 |
| ViT-B/16 224 | load | 2.09 | 10.98 | 6.02 |
| ViT-B/16 224 | pre | 1.79 | 5.93 | 2.82 |
| ViT-B/16 224 | fwd | 15.24 | 20.17 | 4.39 |

These are by-products of the export run. The controlled comparison is in latency.md.
