# Fine-Grained Vehicle Recognition with a CNN Detector and a Vision Transformer

**Calibration, hybrid inference, robustness and explainability on Stanford Cars**

## Abstract

Fine-grained vehicle recognition means telling apart car models that often differ only by a grille, a light cluster or a model year. I compare two fine-tuned models on 195 Stanford Cars classes:
* a single-stage detector, YOLO11s (9.5 M parameters);
* an image classifier, ViT-B/16 at 384 px (86 M parameters).

Both are evaluated with one protocol: the same test images, calibrated probabilities, confidence intervals, paired significance tests and a common latency benchmark. On 8,000 test images:
* YOLO11s reaches 92.45 % top-1, against 91.41 % for the ViT. The paired difference is +1.04 points, McNemar p < 0.001.
* After temperature scaling, both models have a calibration error of about 2 %.
* Their errors are complementary. A log-linear fusion of the calibrated probabilities reaches 94.21 %. Calling the ViT only on the 10 % of images where YOLO is uncertain keeps 94.04 % at an estimated 12 ms per image.

A physically modelled degradation study shows that the two architectures fail under different conditions. Explanation maps checked with deletion tests show that both models rely mainly on the car, not on the background.

![Desktop application: YOLO11s detection, ViT-B/16 top-5, agreement check](results/figures/app_demo.gif)

*Recorded from the desktop application (`app/car_detector_app.py`) on Stanford Cars test images. The app shows the raw model scores, not the calibrated probabilities used in the evaluation.*

## Key results

Results are on the Stanford Cars test set (8,000 images, 195 classes), batch 1, on an RTX 5070 Laptop GPU (8 GB). Two test sets are reported:
* **Full:** all 8,000 images.
* **Clean:** 7,959 images. It excludes 41 test photos that also appear elsewhere in the dataset, mostly with a different label (see [Dataset](#dataset-and-evaluation-protocol)).

| system | params | top-1 full [95 % CI] | top-1 clean | top-5 | macro F1 | ECE after T | latency median / P95 (ms) | peak GPU memory |
|---|---:|---|---:|---:|---:|---:|---|---:|
| YOLO11s, 640 px, fp32 | 9.5 M | **92.45** [91.85, 93.01] | 92.73 | 98.84 | 92.29 | 1.74 | **10.1** / 15.8 | 127 MB |
| ViT-B/16, 384 px, bf16 | 86.2 M | 91.41 [90.78, 92.01] | 91.75 | 98.79 | 91.30 | 1.98 | 18.9 / 31.5 | 559 MB |
| fusion: YOLO × ViT, log-linear | 95.7 M | **94.21** | **94.55** | **99.39** | **94.06** | 1.59 | 28.9 † | – |
| adaptive: ViT on low-margin images only | 95.7 M | 94.04 | 94.37 | 99.29 | 93.88 | 1.56 | 12.0 † | – |

How the columns were measured:
* **Latency:** end to end, from JPEG bytes to the class. It is the median over 300 images after 50 warm-up images, with CUDA synchronisation; each model runs in its fastest precision.
* **†** Estimated as the sum of the measured stage medians; not measured as one pipeline.
* **ECE:** 15 bins, after temperature scaling fitted on the validation split.
* **Confidence intervals:** Wilson.
* **Fusion and adaptive:** all their parameters were fitted on validation only.

Details: [Phase 1 metrics](results/phase1/metrics.md), [latency](results/phase1/latency.md), [hybrids](results/phase2/metrics.md).

![Top-1 accuracy with confidence intervals, and calibration before and after temperature scaling](results/figures/model_comparison.png)

**Main findings**

1. **The 9.5 M-parameter detector is slightly more accurate than the 86 M-parameter ViT, and about twice as fast.**
   * The difference (+1.04 points, 95 % CI [+0.44, +1.64]) holds on the clean subset.
   * Top-5 is identical (98.8 %): when one model is wrong, the right class is almost always its 2nd or 3rd choice.
2. **The two models fail on different images,** so combining them works. The fusion gains +1.76 points over YOLO (McNemar p ≈ 10⁻²⁰).
3. **Localisation is not the bottleneck.** Cropping with the true boxes gives no gain over cropping with YOLO's boxes. The errors are confusions between sibling classes, such as model year, cab type or badge-engineered twins.
4. **Robustness depends on the architecture:**
   * YOLO collapses under sensor noise, JPEG artefacts and aliasing, and stays over-confident while it does.
   * The ViT fails first when the car is small in the frame.
5. **Explanations:** the standard Grad-CAM applied to YOLO's class score is *less* faithful than a random baseline. The element-wise HiResCAM is faithful. Both models put 81–94 % of the faithful attribution mass inside the car box.

## Technical contributions

| contribution | status |
|---|---|
| Fine-tuning of YOLO11s (detection + 195-class recognition) and ViT-B/16 at 224 and 384 px | done, test-evaluated |
| One evaluation framework for a detector and a classifier, with accuracy, macro F1, calibration (NLL, Brier, ECE), Wilson and bootstrap intervals, McNemar tests, and full and duplicate-free test sets ([doc](docs/phase1_evaluation.md)) | done, validated |
| A class-score vector for YOLO taken from the detection head before NMS, so that its top-k ranks classes *for the same box* (checked to match `predict()` on 8,000 / 8,000 images) | done, validated |
| Dataset audit: split leakage, exact and perceptual-hash duplicates, label conflicts ([doc](docs/technical_audit.md)) | done |
| Temperature scaling of both models, and selective prediction (risk–coverage) | done, validated |
| Hybrid inference: detect-then-classify crops, probability fusion, and adaptive routing to the ViT ([doc](docs/phase2_hybrid.md)) | done, validated |
| Physically based degradations (PSF blur, Poisson–Gaussian sensor noise, ADC quantisation, aliasing, haze, occlusion, scale), 19 types × 5 severities ([doc](docs/phase5_robustness.md)) | done, validated on 1,950 images |
| Explainability: Grad-CAM, HiResCAM, attention rollout, gradient-weighted attention and occlusion, assessed with deletion tests, localisation, agreement and stability; feature-space retrieval ([doc](docs/phase6_explainability.md)) | done, validated on 345 images |
| Desktop application (PySide6) running both models | done |
| Training ablation, open-set rejection, ONNX / TensorRT deployment | not started, see the [roadmap](#research-roadmap) |

## System architecture

```mermaid
flowchart LR
    IMG["RGB image"] --> LB["letterbox<br/>long side 640, stride 32"]
    LB --> Y["YOLO11s"]
    Y --> BOX["boxes after NMS<br/>(display, crops)"]
    Y --> S["195 class scores of the<br/>top anchor, before NMS"]
    S --> PA["P_A = softmax(logit(s) / T_A)"]
    PA --> G{"top-2 margin<br/>of P_A small?"}
    G -- "no (about 90 % of images)" --> OA["class = argmax P_A"]
    G -- "yes" --> RS
    IMG --> RS["resize 384 × 384<br/>normalise"]
    RS --> V["ViT-B/16"]
    V --> PB["P_B = softmax(z / T_B)"]
    PA --> F["P_D ∝ (P_A^w · P_B^(1−w))^(1/T_D)"]
    PB --> F
    F --> OD["class = argmax P_D<br/>calibrated confidence"]
```

The diagram shows the adaptive system. The always-fused system skips the margin test. All parameters are fitted on the 1,215 validation images:
* temperatures T_A = 1.60, T_B = 0.57;
* fusion weight w = 0.56 and T_D = 0.97;
* the margin threshold, chosen to meet a validation accuracy target.

The desktop app runs both branches on every image and reports whether they agree.

## Dataset and evaluation protocol

* **Data:** Stanford Cars (Krause et al., 2013), from the Hugging Face mirror `naufalso/stanford_cars`, because the official download links are down. The mirror has **195 of the 196 classes** (*Ram C/V Cargo Van Minivan 2012* is missing) and 41 fewer images per split. Numbers are therefore not directly comparable with published Stanford Cars results.
* **Splits:**
  * train 6,888 and validation 1,215 images, 15 % per class, seed 0, both from the official training set;
  * test 8,000 images.
  * Every image has exactly one car box.
* **Preprocessing:**
  * YOLO: letterbox at 640 px.
  * ViT: resize of the full image to 384 × 384 (aspect ratio not preserved), ImageNet normalisation.
* **Integrity checks** ([audit](docs/technical_audit.md)):
  * no train / validation overlap;
  * class order identical for both models;
  * 39 groups of exact duplicates and 67 near-duplicate pairs (perceptual hash, checked visually).
  * 41 test images duplicate another photo, almost always with a conflicting label. They are removed in the **clean** test set (7,959 images).
* **A detector scored as a classifier:**
  * YOLO's prediction is the class of its highest-scoring box. An image with no box counts as wrong.
  * Its top-k ranks the 195 sigmoid scores of that same box.
  * Its probabilities are softmax(logit(s) / T).
  * Both models are then scored by the same code on the same images.
* **Statistics:**
  * Wilson intervals for accuracies;
  * paired bootstrap intervals (2,000 resamples) for differences;
  * exact McNemar tests on discordant images.
* **Model selection:** every threshold, temperature and weight is chosen on validation; the test set is only scored.
* **Limitation:** each model was trained once (one seed). The tests describe these two checkpoints, not the variability of the training recipes.

## Experimental results

### 1. Detector vs classifier

*Is a compact detector competitive with a large classifier on fine-grained recognition?*

The two fine-tuned models were compared on identical images, with paired tests ([details](docs/phase1_evaluation.md)).

![Images where only one model is correct](results/figures/agreement.png)

* YOLO is right on 339 images where the ViT is wrong, and the ViT on 256 where YOLO is wrong.
* Picking the right model for each image would give 95.65 %. That is an oracle bound, not an achievable system.
* The 384 px ViT gains +5.47 points over the 224 px run. The two runs changed several settings at once, so that gain is not attributed to any single change.
* The most frequent cross-brand confusions are badge-engineered twins, the same vehicle sold under two brands: Chevrolet Express / GMC Savana, Dodge / Mercedes-Benz Sprinter.

### 2. Calibration and selective prediction

*Can the confidence scores be used as probabilities, and to reject doubtful images?*

* **Raw scores:** the ViT, trained with label smoothing and MixUp / CutMix, is strongly **under-confident** (ECE 23.4 %). YOLO's softmax over logit scores is over-confident (ECE 5.4 %).
* **After temperature scaling:** one temperature per model, fitted on validation, brings both models to an ECE of about 2 %.

![Risk-coverage curves](results/figures/risk_coverage.png)

* **Rejecting the least confident images:** answering only the 90 % most confident images lowers the error rate:
  * YOLO: from 7.6 % to 3.3 %;
  * ViT: from 8.6 % to 4.7 %;
  * fusion: from 5.8 % to 2.4 %.
* **AURC:** YOLO 1.26 %, ViT 2.34 %, fusion 1.19 %.

### 3. Hybrid inference

*Can the two models be combined to be more accurate, and can that be done cheaply?* ([details](docs/phase2_hybrid.md))

![Accuracy against latency](results/phase2/accuracy_vs_latency.png)

Three hybrids were tested:
* **C, detect then classify:** YOLO's box is cropped and sent to the ViT.
* **D, fusion:** the calibrated probabilities are combined (linear, log-linear, entropy or confidence selection).
* **E, adaptive:** the ViT runs only when YOLO's top-2 margin is small.

Results:
* **Log-linear fusion (a product of experts)** is the best of the D variants: 94.21 %, +1.76 points over YOLO.
* **The adaptive system** sends 10.2 % of the test images to the ViT and keeps 94.04 % at an estimated 12 ms.
* **Cropping** helps the ViT (+1.01 points), but only up to YOLO's level.
  * Ground-truth crops do no better than YOLO crops.
  * Masking the background without enlarging the car does not help, so the gain comes from seeing the car at a higher resolution.

### 4. Optical and sensor robustness

*How does accuracy degrade under physically realistic image formation, and do the confidences stay meaningful?* ([details](docs/phase5_robustness.md))

![Accuracy loss in points against clean images, per degradation and severity](results/phase5/heatmap.png)

Setup:
* 1,950 clean test images, 10 per class, at a 640 px working resolution.
* The degradations are applied in linear RGB:
  * PSF convolution with an MTF50 check;
  * a Poisson–Gaussian sensor model in electrons;
  * ADC quantisation;
  * nearest and area resampling;
  * JPEG compression, haze, occlusion and scale.

Mean accuracy over the 5 severities:

| condition | YOLO11s | ViT-B/16 | fusion |
|---|---:|---:|---:|
| clean | 92.8 | 92.1 | 94.4 |
| low light (photon-limited) | 46.5 | **84.0** | 80.5 |
| JPEG compression | 75.3 | **88.5** | 88.6 |
| nearest-neighbour resampling | 28.6 | **71.8** | 62.3 |
| scale (car shrunk to 0.8–0.3×) | 81.7 | 69.0 | **84.7** |
| occlusion of the car | 58.0 | 72.9 | **74.6** |

* **YOLO is hurt by aliasing, not by the loss of resolution.** At the same sampling factor f = 3, anti-aliased (area) resampling gives 89 %, against 35 % for nearest-neighbour resampling.
* **YOLO becomes over-confident under degradation.** Its worst-condition ECE is 46 %, against 19.7 % for the ViT.
* **The fixed-weight fusion inherits YOLO's confident failures.** It falls below the ViT alone in low light and under aliasing. Fitted on clean images, it is not a robust combination.

### 5. Explainability and feature space

*Which image regions support each model's decision, and are the explanation methods faithful?* ([details](docs/phase6_explainability.md))

![Explanation maps of both models on correct and incorrect predictions](results/phase6/gallery.png)

* **Faithfulness (deletion test, lower is better):** greying cells in the order a map ranks them, rather than at random, lowers the area under the deletion curve:
  * ViT gradient-weighted attention: 0.18, against 0.56 for a random order;
  * YOLO HiResCAM: 0.27, against 0.39.
* **Grad-CAM on YOLO is worse than random** (0.49): the averaged channel weights light up sky and road.
* **Background:**
  * Faithful maps put 81–94 % of their mass inside the car box, which covers 55 % of the image on average.
  * Wrong predictions are not associated with more attention to the background.
* **Stability:** under noise, the ViT's maps stay stable (Spearman ≥ 0.91). YOLO's change more (0.67–0.77), in line with section 4.
* **Feature space:** nearest-neighbour retrieval with the ViT's [CLS] features reaches 88.0 % top-1. YOLO's image-level pooled feature reaches 53.9 %; it encodes the scene more than the car, and it is not the feature its classifier reads.
* **Integrated gradients** were tried and dropped: the completeness error did not converge at an affordable number of steps.

## Limitations

* **Closed set.** Both models always answer with one of 195 classes, mostly cars from 1991 to 2012. A modern or unseen vehicle receives a wrong but possibly confident label. Open-set rejection has not been implemented yet.
* **Dataset.**
  * Stanford Cars photos are mostly well-framed, single-car images, so the accuracies do not transfer directly to traffic or surveillance footage.
  * The mirror misses one class and 41 images per split.
  * Some labels conflict between duplicated photos.
* **Single training run per model.** The confidence intervals cover test-set sampling, not training variance. The +1.04-point gap between YOLO and the ViT is significant for these checkpoints, but a re-trained ViT could land on either side.
* **Confounded training changes.** The 224 → 384 px ViT runs differ in resolution, learning rate and schedule, regularisation and augmentation, so the +5.5-point gain is not attributed to any one of them (ablation pending).
* **Robustness.** The degradations are simulated, on 1,950 images. The fusion parameters were fitted on clean data only.
* **Explanations.** They are measured on an 8 × 8 grid with grey deletion, which is itself out of distribution. There are no part annotations, so statements about grilles or headlights are visual only.
* **Latency.** It was measured on one laptop GPU. The hybrid latencies are estimates from stage timings.

## Quick start

Tested on Windows 11 with Python 3.11.9 and an RTX 5070 Laptop GPU (CUDA 13.0).

```bash
git clone https://github.com/SamiBoujra/car-detection.git
cd car-detection
python -m venv .venv
.venv\Scripts\activate                 # Linux / macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
pytest                                 # 38 unit tests, no GPU or data needed
```

**Dataset.** Download the parquet files of the Hugging Face dataset `naufalso/stanford_cars` into `data/stanford_cars/parquet/`, then build the images, the COCO annotations and the splits:

```bash
python scripts/prepare_dataset.py
python scripts/make_splits.py
```

**Checkpoints.** The trained weights are not in the repository: 19 MB for YOLO, 330 MB for the ViT. Training them reproduces the models, and the app expects them here:

```
outputs/train/yolo11s_cars/weights/best.pt                         # python scripts/train_yolo.py  (~6 h)
outputs/vit/vit_b16_384_improved/best.pt + test_metrics.json       # python scripts/train_vit.py   (~1 h)
```

**Inference and GUI:**

```bash
python app/car_detector_app.py                 # open or drop a photo; "Models" selects other weights
python scripts/export_predictions.py           # batch inference on val / test: logits, scores, features
```

## Reproducing the experiments

Each script has its settings in a block at the top of the file. Each run writes its settings and the library versions next to its outputs. Raw predictions go to `outputs/`, which is not tracked by Git. Reported results go to `results/`.

| experiment | command(s), in order | needs | GPU | output | doc |
|---|---|---|---|---|---|
| dataset statistics and audit | `analyze_dataset.py`, `audit_dataset.py` | dataset | no | `results/audit/` | [audit](docs/technical_audit.md) |
| training | `train_yolo.py`, `train_vit.py` | dataset | yes (~6 h, ~1 h) | `outputs/train/`, `outputs/vit/` | below |
| model comparison (Phase 1) | `export_predictions.py` → `evaluate_models.py` → `benchmark_latency.py` | both checkpoints | export and latency | `results/phase1/` | [evaluation](docs/phase1_evaluation.md) |
| hybrid inference (Phase 2) | `run_roi_classification.py` → `evaluate_hybrids.py` | Phase 1 outputs | crops only | `results/phase2/` | [hybrids](docs/phase2_hybrid.md) |
| robustness (Phase 5) | `run_robustness.py` → `evaluate_robustness.py` | Phase 2 parameters | yes (~1 h) | `results/phase5/` | [robustness](docs/phase5_robustness.md) |
| explainability (Phase 6) | `run_explain.py` → `evaluate_explain.py` | Phase 2 parameters | yes (~45 min) | `results/phase6/` | [explainability](docs/phase6_explainability.md) |
| README figures | `make_report_figures.py`, `make_figures.py` | Phase 1–2 outputs | no | `results/figures/` | – |

**Training recipe of the 384 px ViT.** These settings differ from the first 224 px run:
* 384 px checkpoint (`google/vit-base-patch16-384`);
* learning rate 1e-4 instead of 5e-5;
* 2 warm-up epochs;
* layer-wise learning-rate decay 0.75;
* stochastic depth 0.1;
* RandAugment;
* MixUp / CutMix on half of the batches;
* 30 epochs instead of 20, effective batch 32;
* no weight decay on norms, biases and embeddings.

Label smoothing (0.1) and weight decay (0.05) are the same in both runs. YOLO11s was fine-tuned from COCO weights for 80 epochs at 640 px.

## Repository structure

```
src/cardetector/
    models.py          loads both models; YOLO class-score vector from the detection head
    evaluation.py      accuracy, F1, calibration, Wilson / bootstrap intervals, McNemar
    fusion.py          probability fusion, selection rules, AUROC
    roi.py             crops, margins, letterbox and background masking
    degradations.py    optical, sensor and digital degradation models, MTF50, SNR
    explain.py         Grad-CAM, HiResCAM, attention maps, occlusion, deletion test
    duplicates.py      duplicated test photos (clean subset)
    dataset.py, cars_meta.py, detector.py, inference.py, metrics.py, env.py
scripts/               data preparation, training, evaluation and figures (one script per step)
app/                   desktop application (PySide6)
docs/                  audit, roadmap and one document per study (method, equations, results)
results/               reported metrics (Markdown / JSON / CSV) and figures
tests/                 unit tests on synthetic inputs with known answers
```

## Research roadmap

| research question | status |
|---|---|
| Is a compact detector competitive with a ViT for fine-grained recognition, under one protocol? | **done** |
| Are the confidence scores calibrated, and usable for rejection? | **done** (in-distribution) |
| Can a detector and a classifier be combined accurately and cheaply? | **done** |
| How do optical, sensor and compression degradations affect each architecture and its confidence? | **done** |
| What do the models look at, and are the explanation methods faithful? | **done** |
| Which training changes explain the 224 → 384 px ViT gain, and how large is the seed variance? | planned: about 20 GPU-hours of re-training |
| Can unknown vehicles be rejected (open-set recognition: MSP, energy, Mahalanobis, kNN)? | planned: needs an out-of-distribution test set |
| How fast are the models after ONNX / TensorRT export and quantisation, and how much accuracy is lost? | planned |
| Does a crop-trained ViT, or degradation-aware training, close the gaps found above? | planned |

## References

* Krause, Stark, Deng, Fei-Fei. *3D Object Representations for Fine-Grained Categorization.* ICCV Workshops 2013. [doi:10.1109/ICCVW.2013.77](https://doi.org/10.1109/ICCVW.2013.77)
* Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
* Ultralytics YOLO11. [docs.ultralytics.com/models/yolo11](https://docs.ultralytics.com/models/yolo11/)
* Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
* Naeini, Cooper, Hauskrecht. *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* AAAI 2015. [doi:10.1609/aaai.v29i1.9602](https://doi.org/10.1609/aaai.v29i1.9602)
* Geifman, El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017. [arXiv:1705.08500](https://arxiv.org/abs/1705.08500)
* Hinton. *Training Products of Experts by Minimizing Contrastive Divergence.* Neural Computation 2002. [doi:10.1162/089976602760128018](https://doi.org/10.1162/089976602760128018)
* McNemar. *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika 1947. [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996)
* Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* JASA 1927. [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)
* Efron. *Bootstrap Methods: Another Look at the Jackknife.* Annals of Statistics 1979. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)
* Hendrycks, Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
* Foi, Trimeche, Katkovnik, Egiazarian. *Practical Poissonian-Gaussian Noise Modeling and Fitting for Single-Image Raw-Data.* IEEE TIP 2008. [doi:10.1109/TIP.2008.2001399](https://doi.org/10.1109/TIP.2008.2001399)
* Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
* Draelos, Carin. *Use HiResCAM instead of Grad-CAM for faithful explanations of convolutional neural networks.* [arXiv:2011.08891](https://arxiv.org/abs/2011.08891)
* Abnar, Zuidema. *Quantifying Attention Flow in Transformers.* ACL 2020. [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
* Chefer, Gur, Wolf. *Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers.* ICCV 2021. [arXiv:2103.15679](https://arxiv.org/abs/2103.15679)
* Zeiler, Fergus. *Visualizing and Understanding Convolutional Networks.* ECCV 2014. [arXiv:1311.2901](https://arxiv.org/abs/1311.2901)
* Petsiuk, Das, Saenko. *RISE: Randomized Input Sampling for Explanation of Black-box Models.* BMVC 2018. [arXiv:1806.07421](https://arxiv.org/abs/1806.07421)
* Sundararajan, Taly, Yan. *Axiomatic Attribution for Deep Networks.* ICML 2017. [arXiv:1703.01365](https://arxiv.org/abs/1703.01365)
* Training recipe:
  * Zhang et al., *mixup*, [arXiv:1710.09412](https://arxiv.org/abs/1710.09412);
  * Yun et al., *CutMix*, [arXiv:1905.04899](https://arxiv.org/abs/1905.04899);
  * Cubuk et al., *RandAugment*, [arXiv:1909.13719](https://arxiv.org/abs/1909.13719);
  * Huang et al., *Deep Networks with Stochastic Depth*, [arXiv:1603.09382](https://arxiv.org/abs/1603.09382);
  * Szegedy et al., *Rethinking the Inception Architecture* (label smoothing), [arXiv:1512.00567](https://arxiv.org/abs/1512.00567).

## Notes and licences

* With transformers 5.x, set `USE_HUB_KERNELS=NO`. Otherwise the library contacts the Hub at every `train()` / `eval()` call, and long runs can fail with HTTP 429 errors.
* Stanford Cars is for non-commercial research use only. Ultralytics YOLO11 is distributed under AGPL-3.0.
