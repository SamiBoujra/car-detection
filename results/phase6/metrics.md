# Phase 6 results: explainability and feature space

Images: random 195, vit_error 75, yolo_error 75. 95 % bootstrap CIs (2000 resamples) unless stated. Method details: docs/phase6_explainability.md.

## 1. Faithfulness: deletion test (random set)

AUC = mean of p_k / p_0 while the 8 x 8 cells are greyed in the map's order (lower = more faithful).

| method | deletion AUC | minus random order | images better than random |
|---|---|---|---|
| YOLO random order | 0.393 [0.376, 0.410] | | |
| YOLO Grad-CAM | 0.492 [0.465, 0.521] | 0.100 [0.075, 0.125] | 28% |
| YOLO HiResCAM | 0.272 [0.252, 0.292] | -0.121 [-0.138, -0.103] | 83% |
| YOLO occlusion | 0.207 [0.182, 0.231] | -0.186 [-0.207, -0.164] | 89% |
| VIT random order | 0.555 [0.532, 0.577] | | |
| ViT rollout | 0.241 [0.223, 0.261] | -0.313 [-0.333, -0.295] | 98% |
| ViT grad-attention | 0.183 [0.169, 0.198] | -0.372 [-0.389, -0.354] | 99% |
| ViT occlusion | 0.236 [0.211, 0.264] | -0.318 [-0.339, -0.297] | 97% |

Occlusion is partly circular here (its map is built from single-cell deletions): a reference, not a competitor.

## 2. Car vs background (true box, random set)

Box share of the image area (= mass inside for a uniform map): 0.554 [0.529, 0.577]

| method | map mass inside the box | excess over area share | empty maps |
|---|---|---|---|
| YOLO Grad-CAM | 0.345 [0.301, 0.391] | -0.207 [-0.246, -0.167] | 10 |
| YOLO HiResCAM | 0.939 [0.926, 0.951] | 0.385 [0.365, 0.406] | 0 |
| YOLO occlusion | 0.853 [0.837, 0.869] | 0.299 [0.278, 0.323] | 0 |
| ViT rollout | 0.645 [0.625, 0.663] | 0.091 [0.084, 0.099] | 0 |
| ViT grad-attention | 0.811 [0.800, 0.822] | 0.258 [0.243, 0.273] | 0 |
| ViT occlusion | 0.844 [0.826, 0.862] | 0.291 [0.268, 0.313] | 0 |

## 3. Agreement between maps (Spearman on the 8 x 8 grid, random set)

'Different images' pairs each map with the other method's map of another image: the agreement explained by a common layout (cars near the centre) alone.

| pair | same image | different images | top-16 cell IoU |
|---|---|---|---|
| YOLO HiResCAM vs YOLO occlusion | 0.255 [0.229, 0.282] | 0.176 [0.150, 0.203] | 0.285 [0.269, 0.303] |
| YOLO Grad-CAM vs YOLO occlusion | -0.021 [-0.051, 0.011] | -0.058 [-0.086, -0.029] | 0.119 [0.105, 0.134] |
| YOLO Grad-CAM vs YOLO HiResCAM | -0.065 [-0.114, -0.017] | -0.087 [-0.130, -0.042] | 0.122 [0.103, 0.143] |
| ViT grad-attention vs ViT occlusion | 0.285 [0.259, 0.314] | 0.142 [0.112, 0.171] | 0.360 [0.342, 0.378] |
| ViT rollout vs ViT occlusion | 0.195 [0.167, 0.226] | 0.106 [0.078, 0.133] | 0.298 [0.283, 0.315] |
| ViT rollout vs ViT grad-attention | 0.769 [0.752, 0.786] | 0.426 [0.397, 0.454] | 0.583 [0.561, 0.606] |
| YOLO occlusion vs ViT occlusion | 0.108 [0.086, 0.130] | 0.047 [0.024, 0.070] | 0.249 [0.237, 0.264] |
| YOLO HiResCAM vs ViT grad-attention | 0.552 [0.530, 0.573] | 0.450 [0.426, 0.475] | 0.382 [0.363, 0.402] |

## 4. Stability under degradation (random set)

Spearman between the map of the clean image and of the degraded image, same target class. Degradations: {'gaussian_psf': 2, 'low_light': 60, 'jpeg': 8}.

| method | gaussian_psf | low_light | jpeg |
|---|---|---|---|
| YOLO Grad-CAM | 0.40 [0.35, 0.45] | 0.10 [0.05, 0.15] | 0.27 [0.22, 0.32] |
| YOLO HiResCAM | 0.77 [0.74, 0.79] | 0.67 [0.65, 0.69] | 0.76 [0.73, 0.78] |
| YOLO occlusion | 0.40 [0.37, 0.43] | 0.23 [0.20, 0.26] | 0.34 [0.31, 0.37] |
| ViT rollout | 0.96 [0.96, 0.97] | 0.94 [0.93, 0.94] | 0.97 [0.96, 0.97] |
| ViT grad-attention | 0.95 [0.94, 0.95] | 0.91 [0.91, 0.92] | 0.92 [0.91, 0.92] |
| ViT occlusion | 0.59 [0.57, 0.61] | 0.55 [0.53, 0.57] | 0.54 [0.52, 0.56] |

Share of images whose prediction changes: gaussian_psf: YOLO 14%, ViT 9%; low_light: YOLO 48%, ViT 9%; jpeg: YOLO 21%, ViT 11%

## 5. Correct vs wrong predictions (all images)

Difference correct − wrong (unpaired bootstrap). The error sets are over-sampled; correct images come mostly from the random set, so the groups also differ in difficulty.

| method | n correct / wrong | deletion AUC | deletion − random | box excess |
|---|---|---|---|---|
| YOLO Grad-CAM | 224 / 121 | 0.114 [0.069, 0.156] | 0.042 [0.003, 0.080] | -0.055 [-0.112, 0.002] |
| YOLO HiResCAM | 224 / 121 | 0.054 [0.018, 0.086] | -0.019 [-0.050, 0.010] | -0.021 [-0.055, 0.018] |
| YOLO occlusion | 224 / 121 | 0.070 [0.038, 0.100] | -0.003 [-0.033, 0.029] | 0.028 [-0.009, 0.067] |
| ViT rollout | 216 / 129 | 0.037 [0.004, 0.068] | -0.043 [-0.076, -0.007] | -0.014 [-0.027, -0.002] |
| ViT grad-attention | 216 / 129 | 0.028 [0.004, 0.049] | -0.052 [-0.084, -0.017] | -0.029 [-0.052, -0.007] |
| ViT occlusion | 216 / 129 | 0.069 [0.029, 0.108] | -0.011 [-0.048, 0.028] | 0.007 [-0.024, 0.037] |

## 6. Feature space: nearest training images (clean test set)

Cosine after centring on the training mean; 10 neighbours; brand / body purity = share of the 10 neighbours with the query's brand / body type (body: 'Unspecified' queries excluded). Accuracy CIs: Wilson.

| embedding | dim | 1-NN accuracy | 10-NN vote accuracy | brand purity | body purity |
|---|---|---|---|---|---|
| YOLO | 512 | 0.5390 [0.5280, 0.5499] | 0.5729 [0.5620, 0.5838] | 0.447 [0.440, 0.454] | 0.570 [0.563, 0.576] |
| ViT | 768 | 0.8800 [0.8727, 0.8870] | 0.8980 [0.8911, 0.9044] | 0.897 [0.892, 0.901] | 0.919 [0.915, 0.923] |
| chance | | | | 0.046 | 0.149 |

Figures: gallery.png, deletion.png, stability.png, pca.png, retrieval.png
