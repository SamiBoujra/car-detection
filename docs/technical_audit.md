# Technical audit (Phase 0)

Scope: the YOLO11s vs ViT-B/16 car recognition project as of this audit, its data, training runs, evaluation and reported results. Nothing was retrained or overwritten. All numbers below come from two read-only scripts and can be regenerated:

```bash
python scripts/audit_dataset.py   # -> results/audit/dataset_audit.json, near_duplicates.csv
python scripts/audit_results.py   # -> results/audit/results_audit.json
```

## 1. What exists

| Component | Implementation | Output |
|---|---|---|
| Data preparation | `prepare_dataset.py`: HF parquet mirror -> JPEG files + COCO json, class metadata parsed from names | `data/stanford_cars/` |
| Split | `make_splits.py`: stratified 15 % of train as validation, seed 0, YOLO folder layout | `splits.json`, `data.yaml` |
| YOLO11s | Ultralytics fine-tuning from COCO weights, 640 px, 80 epochs, SGD, `best.pt` = best val mAP50-95 (epoch 70) | `outputs/train/yolo11s_cars` |
| YOLO evaluation | pycocotools box AP on test, conf 0.001, NMS IoU 0.7, max 300 det; classification view derived from detections | `outputs/eval/...` |
| ViT-B/16 | two full fine-tuning runs (224 px / 20 ep; 384 px / 30 ep with LLRD, drop path, RandAugment, MixUp/CutMix), `best.pt` = best val top-1 | `outputs/vit/...` |
| Comparison | top-1/top-5/brand, per-image agreement, McNemar test, figures | `results/` |
| App | PySide6, runs both models on one image | `app/` |

## 2. Dataset integrity

### 2.1 Deviation from the official release

The official Stanford Cars dataset (Krause et al., 2013) has 196 classes and 16,185 images: 8,144 train and 8,041 test. The original download page has been offline since about 2023, so the project uses the Hugging Face mirror `naufalso/stanford_cars`.

| | official | this project |
|---|---:|---:|
| classes | 196 | **195** |
| train images | 8,144 | 8,103 |
| test images | 8,041 | 8,000 |

The mirror's label list still contains 196 names. The class that is missing from the data is **`Ram C/V Cargo Van Minivan 2012`**, and its absence explains exactly the 41 missing images in each split. The most likely cause is the `/` in the class name, but this is not verified.

Consequences:
* Results are on a 195-class subset. They are **not directly comparable** with published Stanford Cars numbers.
* The mirror revision and file hashes are not recorded, so the data cannot be re-downloaded and verified byte for byte. The parquet SHA-256 prefixes are `ef0857754e25127c`, `33bef1103f37f26f`, `7de9715d0072c410` and `ca2bb2ec8685e66f`; the full hashes should be stored in the repository.

### 2.2 Class balance

| split | images | per class: min | mean | max |
|---|---:|---:|---:|---:|
| train (after split) | 6,888 | 20 | 35.3 | 58 |
| val | 1,215 | 4 | 6.2 | 10 |
| test | 8,000 | 24 | 41.0 | 68 |

The classes are mildly unbalanced (about 1:3). The validation split is correctly stratified: every class has between 13.3 % and 16.7 % of its training images in validation. **The validation set is small.** With about 6 images per class, the standard error of a validation accuracy near 92 % is √(0.92·0.08/1215) ≈ 0.8 percentage points. That is the same size as the epoch-to-epoch differences used to choose the checkpoint.

### 2.3 Split separation and duplicates

* Train and validation do not share any file, and together they reproduce the training set exactly.
* Train and test reuse the same file names (`00001.jpg`, …) for different images. This is harmless in the current code, which always keeps the split folder in the path, but it is a trap for future tooling.

Duplicates were searched with two methods:
* **Exact duplicates:** MD5 hash of the file bytes.
* **Near-duplicates:** a 64-bit difference hash (dHash), Hamming distance ≤ 4, followed by a visual check of every candidate pair.

| | exact (identical bytes) | near-duplicate, visually confirmed same photo |
|---|---:|---:|
| pairs, all splits | 39 | 8 (out of 28 dHash candidates; the other 20 are different studio photos with similar layout) |
| test–train pairs | 18 | 4 |
| test–val pairs | 1 | 2 |
| pairs with **different labels** | **37 of 39** | **8 of 8** |

The duplicates nearly always carry **conflicting labels**. The same photo is labelled for example:
* *Chevrolet Express Van 2007* and *Chevrolet Express Cargo Van 2007*;
* *Dodge Caliber Wagon 2007* and *2012*;
* *Rolls-Royce Phantom* and *Ghost*;
* *Audi 100* and *Audi V8*;
* *Ferrari 458 Italia Convertible* and *Coupe*.

At least one of the two labels in each pair is wrong. Whether these conflicts exist in the official release or come from the mirror cannot be checked locally.

Effect on the reported test results ([results_audit.json](../results/audit/results_audit.json)):
* **25 test images** have the same photo in train or val, and **24** of them have a different label there.
* On these 24 images, **the ViT predicts the label of the training copy 22 times, and YOLO 18 times**. Both models memorised the training label, and the test protocol scores this as an error.
* Excluding the 25 images changes top-1 from 92.45 % to 92.65 % for YOLO and from 91.44 % to 91.69 % for the ViT. The **headline numbers move by about 0.2 points**.
* The **error analysis changes more**. Part of the "both models predict the same wrong class" group (226 images) is label noise, not model error. It is currently interpreted as visual confusion.

### 2.4 Labels and boxes

* The YOLO class order (`data.yaml`) and the ViT class order (categories sorted by id) are identical, and all 8,103 YOLO label files carry the correct class. **0 inconsistencies.**
* There is exactly one box per image. All boxes lie inside the image and have a positive area.
* Box area relative to the image: median 0.54, 5th percentile 0.27, minimum 0.03. The cars are large, which limits how much a crop-then-classify pipeline can gain.
* 34 images are grayscale. Both pipelines convert them to 3 channels: PIL `convert("RGB")` for the ViT, OpenCV `IMREAD_COLOR` for YOLO.

## 3. Training configurations

| | YOLO11s | ViT-B/16 (384, improved) |
|---|---|---|
| init | COCO detection weights | ImageNet-21k pretraining, fine-tuned on ImageNet-1k at 384 px |
| supervision | **class + bounding box** | class only |
| input | 640 px, letterbox (aspect ratio kept) | 384×384, **resized without keeping the aspect ratio** |
| optimiser / schedule | SGD 0.01, momentum 0.937, 3 warm-up epochs, linear decay to 0.01·lr0 | AdamW, LLRD 0.75, 2 warm-up epochs + cosine, effective batch 32 |
| augmentation | mosaic (off for last 10 epochs), HSV, translate 0.1, scale 0.5, horizontal flip | RandomResizedCrop (0.7–1), flip, RandAugment(2, 9), MixUp/CutMix p = 0.5, label smoothing 0.1, drop path 0.1 |
| epochs | 80 (best: 70) | 30 (best: 26, tied with 3 other epochs) |
| checkpoint selection | **val box mAP50-95** | **val top-1** |
| seeds | 1 (deterministic=True) | 1 (no cuDNN determinism, bf16 autocast) |

Notes:
* `args.yaml` lists `auto_augment: randaugment` and `erasing: 0.4`. In Ultralytics these are classification-task arguments and should have no effect on detection training. This is not verified in the training log.
* The ViT checkpoint is chosen with a strict `>`, so the first of the 4 tied epochs is kept. With a 0.8-point standard error on validation, the choice among late epochs is mostly noise. This matters little for the final number, but no claim should rely on it.

## 4. Evaluation protocol: are the two models comparable?

### 4.1 Classification accuracy

Top-1 is comparable in definition: one predicted class per image, scored against the single ground-truth class. YOLO's prediction is the class of its highest-scoring box, and an image without a box counts as wrong (2 images). This is a reasonable, explicitly defined protocol.

It ignores localisation, so I checked how good YOLO's top box actually is:
* median IoU with the ground-truth box: **0.965**;
* top box with IoU < 0.5: **0.24 %** of images;
* correct class but IoU < 0.5: **12 images**;
* correct class **and** IoU ≥ 0.5: 92.30 % (vs 92.45 % for class only).

So the top-1 numbers are not inflated by badly localised boxes.

### 4.2 Top-5 accuracy is not comparable

For the ViT, top-5 is the 5 highest classes of a 195-way softmax. For YOLO, it is the distinct classes among its boxes after NMS. **7,958 of the 8,000 test images have fewer than 5 distinct YOLO classes**, so YOLO's "top-5" is in practice a top-1 or top-2. The README statement "the ViT is better at top-5" compares two different quantities. A comparable YOLO top-k needs the full class-score vector of the selected box, taken before NMS. That vector is a set of independent sigmoid scores, not a probability distribution, so top-k is well defined but probabilities are not directly comparable with the ViT's softmax.

### 4.3 What the comparison measures

The comparison is between two **systems**, not two architectures. Besides the network type (CNN detector vs transformer classifier), they differ in:
1. **Supervision.** YOLO uses the ground-truth boxes during training and the ViT does not. This is the largest asymmetry: the detector is told where the car is.
2. **Input.** 640 px with the aspect ratio kept, against 384 px resized to a square. Cars are wide: the median aspect ratio is about 1.5, so the ViT sees horizontally compressed cars.
3. **Pretraining.** COCO detection against ImageNet-21k classification.
4. **Selection criterion and schedules,** as listed in section 3.

The conclusion "YOLO11s is slightly better on top-1" is therefore correct for these two trained systems on this test set. It does **not** show that detection-based recognition is better than transformer classification. Phase 2 (crop then classify, with oracle boxes) is the experiment that separates localisation from classification.

### 4.4 Statistical significance

The audit recomputed the significance figures from the saved per-image predictions.

> **Later correction (Phase 1).** The ViT top-1 below (91.44 %) breaks two exact bf16 logit ties in the ViT's favour. With ties broken as argmax does, consistently with the confusion matrix, the ViT top-1 is 91.41 %. YOLO's lead is then +1.04 points: 339 vs 256 discordant images, p = 0.00076. The table is kept as it was computed at the audit; see [phase1_evaluation.md](phase1_evaluation.md), section 7.

| | value |
|---|---|
| YOLO top-1 | 92.45 % (Wilson 95 % CI 91.85–93.01) |
| ViT top-1 | 91.44 % (Wilson 95 % CI 90.80–92.03) |
| difference | +1.01 points (paired bootstrap 95 % CI +0.43 to +1.60) |
| discordant pairs | 336 only YOLO correct, 255 only ViT correct |
| McNemar, exact | p = 0.00098 |
| McNemar, χ² with continuity correction | χ² = 10.83 |

The individual confidence intervals overlap, but this does not contradict the significant paired test. The paired test removes the image-difficulty variance that both models share.

**Limitation:** these tests treat the two trained models as fixed and only account for the random sampling of test images. They do not include **training variance**. With one seed per model, we cannot say whether a re-trained ViT would land above or below a re-trained YOLO. p = 0.001 is evidence about these two checkpoints, not about the two training recipes.

### 4.5 Latency and training time

* **Latency is not comparable.**
  * YOLO: the full `predict()` call in FP32, including preprocessing and NMS (median 11.2 ms, P90 16.4 ms), measured during evaluation with data loading running in parallel threads.
  * ViT: forward pass only in bf16, on an already preprocessed tensor (5.2 ms).
  * Neither measurement reports P95, standard deviation, throughput or memory.
* **Training time is not comparable.**
  * The 224 px ViT run took 674 s per epoch, against 107 s per epoch for the 384 px run, which processes about 3× more tokens. This points to an external slowdown (power state or GPU clocks).
  * YOLO's 273 s per epoch includes a full validation pass with mAP every epoch.

### 4.6 Use of the test set

The test set was evaluated after the first ViT run (85.97 %), and the second ViT configuration was designed afterwards. The changes were motivated by validation behaviour and general practice, not tuned on test numbers, but the decision was taken with the test result known. With only two configurations the optimistic bias is small, but it is not zero. From now on every choice should be made on validation, and the test set used once per final configuration, with a logged record of every test evaluation.

### 4.7 Stored predictions

* **ViT:** `test_predictions.csv` keeps the top-1 confidence and the top-5 names, but **not the full probability vectors or logits**. NLL, Brier score, ECE, fusion and post-hoc OOD scores therefore need one more inference pass. That costs minutes, not a retraining.
* **YOLO:** only post-NMS boxes are stored, with the max class score of each box. The per-class score vector is not stored.

## 5. Methodological issues ranked by severity

| # | Severity | Issue | Effect | Fix | Needs retraining |
|---|---|---|---|---|---|
| 1 | High | Duplicated photos across splits with conflicting labels (25 test images, 24 conflicts; 37/39 exact duplicate groups conflict overall) | label noise in train and test; models are penalised for reproducing a training label; error analysis mixes noise and real confusion | report results on the official test set **and** on a de-duplicated test set; list the conflicting images; never use them for error analysis | no (evaluation); yes if train labels are cleaned |
| 2 | High | YOLO top-5 not defined like the ViT top-5 | README claim about top-5 is not valid | YOLO top-k from the pre-NMS class-score vector of the selected box, or drop YOLO top-5 | no |
| 3 | High | Comparison confounded by box supervision, input resolution and aspect handling, pretraining, selection metric | "YOLO beats ViT" is a system-level statement only | Phase 2: ViT on GT crops (oracle) and on YOLO crops; same-resolution / aspect-preserving ViT input | partly (crop-trained ViT) |
| 4 | High | 195 instead of 196 classes, 41 images missing per split, mirror revision not pinned | not comparable with the literature; data not verifiable | document it prominently; store file hashes; obtain the missing class from another licensed copy if possible | no |
| 5 | Medium | Single seed per model; small validation set (SE ≈ 0.8 pt); significance ignores training variance | the 1-point gap may not be stable across retrainings | ≥ 3 seeds for the configurations that are compared; report mean ± SD | yes |
| 6 | Medium | Test set seen before the second ViT design | small optimistic bias | freeze the test set; log every test evaluation | no |
| 7 | Medium | Latency and training-time comparisons use different protocols | ms and hours in the README are only indicative | Phase 1 benchmark: same precision, separate pre/forward/post, warm-up, median/P95/SD, throughput, memory | no |
| 8 | Medium | Probabilities and logits not stored | calibration, fusion, OOD impossible without re-running inference | re-run inference once, store logits and features | no |
| 9 | Medium | Different checkpoint selection criteria (mAP50-95 vs top-1) | YOLO checkpoint not chosen for classification | select both on validation top-1 (YOLO: evaluate the saved epochs, if available) | no / cheap |
| 10 | Medium | ViT "improved" bundles 7 changes | no attribution | Phase 3 ablation | yes |
| 11 | Low | ViT input resized to a square (aspect distortion) | possibly lower ViT accuracy | test letterbox/aspect-preserving input in Phase 2/3 | yes (to train with it) |
| 12 | Low | App decodes with OpenCV, evaluation with PIL | 1 of 200 test images flips (near-ties) | use the same decoding path everywhere | no |
| 13 | Low | Non-deterministic ViT training (bf16, cuDNN) | exact re-runs differ slightly | document; rely on multiple seeds rather than bit-exactness | no |
| 14 | Low | Pretraining data (ImageNet-21k, COCO, later CLIP) may overlap with Stanford Cars images | possible optimistic bias, not measurable here | state as a limitation | no |
| 15 | Low | Two copies of the code (local repository and the `car detector` folder on GitHub) synced by hand; no CI | risk of publishing stale code | one repository as the source of truth; GitHub Actions for unit tests | no |

## 6. Statistical methods used in this audit

* **Wilson interval** for a proportion p̂ = k/n:

  (p̂ + z²/2n ± z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n), with z = 1.96.

  Compared with p̂ ± z·√(p̂(1−p̂)/n), it has better coverage when p̂ is close to 0 or 1.
* **Paired bootstrap.**
  1. Resample the 8,000 test images with replacement, 10,000 times.
  2. Each time, compute the mean of d_i = 1[YOLO correct] − 1[ViT correct].
  3. The 2.5th and 97.5th percentiles of those means give the confidence interval.

  Resampling pairs keeps the correlation between the two models on the same image.
* **McNemar test.** Only the discordant images carry information: b images where only YOLO is right, c images where only the ViT is right. Under H₀ (both models equally accurate), each discordant image is equally likely to go either way, so b ~ Binomial(b + c, ½). The exact two-sided p-value is 2·P(X ≤ min(b, c)). The χ² version, (|b − c| − 1)²/(b + c), is its large-sample approximation.
* **dHash.**
  1. Reduce the image to a 9×8 grayscale thumbnail.
  2. Keep one bit per horizontal neighbour pair: is the right pixel brighter?
  3. Compare hashes by Hamming distance.

  Small distances flag candidates that survive re-encoding and resizing. It also matches different photos with the same layout, such as cars centred on white studio backgrounds, so every candidate was checked visually.
