# Phase 2: combining YOLO and the ViT

Question: does combining a detector and a transformer classifier improve fine-grained recognition, and at what cost in latency?

Everything in this phase uses the **existing checkpoints**. No model is retrained.
* Thresholds, weights and temperatures are chosen on the **validation split only**.
* The test set is used once per system, for the final numbers.
* Every system is reported on the full and the clean test set (Phase 1), with paired tests against YOLO.

## Run

```bash
python scripts/run_roi_classification.py   # GPU, ~15 min: the ViT on cropped / masked images (val + test)
python scripts/evaluate_hybrids.py         # CPU, ~1 min: systems A-E, tables, figures -> results/phase2/
```

## Architectures

```mermaid
flowchart LR
    I[image] --> Y[YOLO11s] --> A[A: class of the top box]
    I --> V[ViT-B/16 384] --> B[B: class of the image]
    Y -- top box --> R[ROI: crop / letterbox / mask] --> V2[ViT-B/16 384] --> C[C: class of the ROI]
    Y -- p_Y --> F((fusion))
    V -- p_V --> F --> D[D: fused class]
    Y -- p_Y --> G{YOLO unsure?}
    G -- no --> E1[E: YOLO answer]
    G -- yes --> V3[ViT] --> F2((fusion)) --> E2[E: fused answer]
```

Notation:
* C = 195 classes.
* YOLO: s ∈ (0,1)^C, the class scores of the top box, taken before NMS (Phase 1).
* ViT: z ∈ ℝ^C, the logits.
* Calibrated probabilities, with temperatures fitted on val in Phase 1:

  p_Y = softmax(logit(s) / T_Y),  p_V = softmax(z / T_V)

### A, B: baselines
These are the Phase 1 models, unchanged.

### C: sequential hybrid (detect, then classify the region)

YOLO's top box b = (x₁, y₁, x₂, y₂), with w = x₂ − x₁ and h = y₂ − y₁, defines a region of interest (ROI). Variants:

| variant | ROI given to the ViT |
|---|---|
| tight | the box, resized to 384 × 384 without keeping the aspect ratio (as in ViT training) |
| margin 10 % / 20 % | box enlarged by m·w left and right and m·h top and bottom, clipped to the image, then resized |
| letterbox | margin-10 % crop resized so that its long side is 384, then padded with grey (aspect ratio kept) |
| background masked | the **whole image**, with the pixels outside the margin-10 % box replaced by grey, then resized as in training |

* Each variant is run twice: once with YOLO's box and once with the **ground-truth box (oracle)**.
  * The oracle shows how much is lost to localisation errors.
  * The difference oracle − YOLO-box is the cost of using YOLO as the localiser.
* Grey = (128, 128, 128). After the ViT's normalisation (mean 0.5, std 0.5), this is exactly 0, the "no signal" input.
* If YOLO finds no box (2 test images), the full image is used.

**Assumption under test:** the ViT was trained on **full images**. A crop changes three things:
1. the scale of the car, which looks larger;
2. the context, since the background disappears;
3. for letterbox, the aspect ratio and the grey bands.

The brief warns, rightly, that a full-image classifier may *not* benefit from crops. If C loses even with oracle boxes, the cause is this train/test mismatch, not the idea of cropping. The fair test of crop-then-classify needs a ViT trained on crops; that is decided after this phase.

The *background masked* variant keeps the geometry the ViT was trained on (same framing, same scale) and only removes context. It is the gentlest test of "does the background help or hurt?".

### D: score-level fusion

Both distributions are calibrated first. Without this, the ViT's under-confidence (T_V = 0.57) would give it too little weight in any rule based on probabilities.

1. **Linear pool (weighted averaging):**

   p = w·p_Y + (1 − w)·p_V

   It never assigns a class less than the mean probability of the two models. It is robust when one model is badly wrong, but it tends to be under-confident.
2. **Log-linear pool (calibrated logit fusion):**

   p ∝ p_Y^w · p_V^(1−w) = softmax( (w·log p_Y + (1−w)·log p_V) / T_D )

   It is a weighted product of experts: a class needs support from both models. A second temperature T_D re-calibrates the product.

   Compatibility of logits: log p_Y and log p_V are both log-probabilities after calibration. This makes them comparable even though YOLO's raw scores are sigmoids and the ViT's are softmax logits.
3. **Entropy selection:** take the answer of the model with the lower entropy

   H(p) = −Σ_c p_c log p_c.

   No parameters. Assumption: lower entropy means more likely right. This only holds if both models are calibrated.
4. **Confidence selection:** take the answer of the model with the higher max_c p_c.

Weights: w is chosen on a grid {0, 0.02, …, 1} to minimise the **validation NLL**, and T_D by the same golden-section search as in Phase 1.

Why NLL and not validation accuracy: with 1,215 images, one image is 0.08 points, so accuracy is flat and noisy as a function of w. NLL is a smooth, proper criterion that uses the full distribution.

### E: adaptive inference (YOLO first, the ViT only when needed)

YOLO is about 2× cheaper than the ViT (Phase 1). It runs on every image. The ViT is called only when YOLO's uncertainty u exceeds a threshold τ, and the answer is then the D fusion:

ŷ = argmax p_Y  if u < τ,  else  argmax p_D

Uncertainty signals, all available after YOLO alone:
* u₁ = 1 − max_c p_Y,c (low confidence);
* u₂ = −(p_(1) − p_(2)) (small margin between the two best classes);
* u₃ = number of boxes with score ≥ 0.25. Phase 1 found 63.8 % top-1 when there are several.

For each signal, sweeping τ gives a curve: accuracy against **f**, the fraction of images for which the ViT is called. The expected latency is

E[t] = t_YOLO + f · t_ViT.

The operating point reported as "E" is the smallest f whose **validation** accuracy is within 0.25 points of always fusing (f = 1). Its test accuracy is then read once.

**Which signal is best?** It is measured by how well each signal ranks YOLO's errors before its correct answers: the AUROC for detecting errors. AUROC = P(u_error > u_correct) is computed with the Mann–Whitney rank formula. 0.5 = useless, 1 = perfect.

### Agreement analysis and the oracle
* Agreement rate, and accuracy when the models agree or disagree.
* AUROC of disagreement as an error detector.
* **Oracle selection:** the share of images where at least one model is right (95.65 %, Phase 1). It is an upper bound on any rule that *chooses* between the two answers. It is **not** reachable, because choosing correctly needs the label.

  Fusion can, in principle, also exceed it on images where both are wrong but the right class is 2nd for both, but this is rare.

### Latency of the hybrids

The hybrids are composed from the stages measured in Phase 1 (same 300-image protocol, median ms) and the crop time measured here:
* C: t_YOLO + t_crop + t_ViT (pre + forward + post)
* D: t_YOLO + t_ViT (decode + pre + forward + post). The models run one after the other; running them in parallel on one GPU would not halve this.
* E: t_YOLO + f · t_ViT

These are **estimates**: a sum of medians is not the median of a sum. The direct measurement belongs to Phase 7.

### Failure taxonomy

Each error of a system goes into the first category that applies:
1. **label conflict**: the test image is a duplicated photo (Phase 0);
2. **badge twin**: the same vehicle sold under two brands (Chevrolet Express ↔ GMC Savana, Dodge ↔ Mercedes-Benz Sprinter, Chevrolet Tahoe ↔ GMC Yukon Hybrid);
3. **same model, other version**: same brand and model family, different year or body (e.g. Audi S4 2007 vs 2012);
4. **same brand, other model**;
5. **other brand**.

For C, a **localisation error** (IoU of YOLO's box with the true box < 0.5) is also counted.

### Limitations known in advance
* The validation split was already used to select the checkpoints:
  * YOLO, by box mAP;
  * the ViT, by top-1.

  Fitting temperatures and weights on the same split is slightly optimistic. A separate calibration split would need retraining with a smaller training set.
* There is one checkpoint per model, so all differences are conditional on these two training runs.
* 1,215 validation images cannot distinguish weights or thresholds whose effects are smaller than about 0.5 points.

## Results (run of 6 December 2026)

Full table: [results/phase2/metrics.md](../results/phase2/metrics.md). Latencies are estimates (see above).

| system | top-1 full | top-1 clean | top-5 | NLL | vs YOLO [95 % CI] | est. ms |
|---|---:|---:|---:|---:|---|---:|
| A YOLO11s | 92.45 | 92.73 | 98.84 | 0.292 | - | 10.1 |
| B ViT-B/16 384 | 91.41 | 91.75 | 98.79 | 0.347 | −1.04 [−1.61, −0.45] | 18.9 |
| C YOLO box → tight crop → ViT | 92.42 | 92.74 | 98.94 | 0.305 | −0.03 [−0.60, +0.55] | 24.9 |
| D log-linear fusion A + B | 94.21 | 94.55 | 99.39 | 0.224 | **+1.76 [+1.41, +2.14]** | 28.9 |
| D log-linear fusion A + C | **94.34** | **94.65** | 99.40 | **0.216** | +1.89 [+1.49, +2.29] | 24.9 |
| E adaptive (ViT on 10 % of images) | 94.04 | 94.37 | 99.29 | 0.246 | +1.59 [+1.25, +1.94] | **12.0** |

![Accuracy vs latency](../results/phase2/accuracy_vs_latency.png)

### C: what the crop changes

![ROI variants](../results/phase2/roi_variants.png)

1. **A tight crop helps the full-image ViT by +1.01 points** (paired 95 % CI [+0.57, +1.45], McNemar p = 10⁻⁵ against B), even though the ViT was never trained on crops. It only reaches YOLO's level, though, not above it.
2. **True boxes are no better than YOLO's boxes** (92.36 vs 92.42; the true-box version is slightly lower, within noise). The median IoU of YOLO's box is 0.965, and only 3 of C's 606 errors have a YOLO box with IoU < 0.5. **Localisation is not a bottleneck in this dataset.**
3. **Where the gain comes from: resolution, not background removal.** The *background masked* variant keeps the full frame, so the car stays at its original scale, and removes the context. It is no better than the plain ViT (+0.12, p = 0.46). The tight crop removes the same context *and* enlarges the car: a car covering 54 % of the image (median) fills the whole 384 × 384 input, which means about 1.8× more pixels on the car. So the ViT gains from **seeing the car larger**, not from seeing less background.

   The 640 px YOLO, which keeps more pixels, being the best single model fits the same explanation. This is an inference from two variants, not a controlled resolution experiment. That experiment belongs to Phase 3.
4. **Letterbox hurts** (−0.64 against B, p = 0.007). Grey bands and a car occupying only part of the square are a pattern the ViT never saw in training. Larger margins also slowly reduce accuracy (tight > +10 % > +20 %), which is consistent with point 3.

### D: fusion

* **The models' errors are complementary enough for fusion to work.**
  * They agree on 91 % of the images, and are then right 96.9 % of the time.
  * On the 9 % where they disagree, YOLO is right 47 % of the time, the ViT 36 %, and the log-linear fusion **67 %**.
* **The log-linear pool (product of experts) is clearly the best rule:**
  * +1.76 points vs YOLO, against +0.73 for the linear pool;
  * best NLL (0.224);
  * validation weight w_YOLO = 0.56, nearly equal, with T_D ≈ 0.97.

  Why the product wins: a correct class is usually ranked high by *both* models, while each model's wrong top-1 is usually ranked low by the other. A product punishes classes that only one model believes in; an average does not.
* **The selection rules** (entropy, confidence) are in between (+1.03 and +1.27). They throw away the information in the 2nd-ranked classes, and their probabilities are less well calibrated (ECE ~3 % vs ~1.5 %).
* **A + C instead of A + B:** 94.34 vs 94.21. The difference is not shown to be significant. But it is **cheaper** (24.9 vs 28.9 ms), because the crop goes through the ViT once and replaces the full-image pass.
* **The gap to the oracle.**
  * Always picking the right model would give 95.65 %, and picking among A, B and C 96.33 %. That needs the true label, so it is not a real system.
  * Fusion reaches 94.21 %, recovering 55 % of the gap between YOLO and the oracle.
  * A large part of the rest cannot be closed by combining these models: **227 test images are wrong in both models with the same wrong class**.

### E: adaptive inference

![Adaptive inference](../results/phase2/adaptive.png)

* YOLO's own uncertainty is a good error detector. The margin between its two best classes ranks its errors with AUROC 0.907; low confidence gives 0.905, and disagreement between the two models only 0.789.
* With the threshold chosen on validation, **the ViT is called on 10.2 % of test images**. The result is 94.04 % top-1 at about 12 ms instead of 28.9 ms: **90 % of the fusion gain at 1.2× the cost of YOLO alone**.
* The curve reaches the always-fuse accuracy at about 15–20 % of images sent to the ViT. Beyond that, calling the ViT only costs time.
* **"Several confident boxes" is a poor signal (AUROC 0.52)**, although Phase 1 found 63.8 % accuracy on those images. It is precise but rare: most of YOLO's errors have a single box, so it only finds a small part of them.

### Failures

| | errors | badge twin | label conflict | other brand | same brand, other model | same model, other version |
|---|---:|---:|---:|---:|---:|---:|
| A YOLO11s | 604 | 48 | 25 | 198 | 182 | 149 |
| B ViT | 687 | 36 | 30 | 203 | 229 | 189 |
| D fusion A + B | 463 | 42 | 29 | **101** | 150 | **141** |

* **Fusion mostly removes the coarse errors:** "other brand" errors halve (198 → 101). Errors between versions of the same model barely change (149 → 141). Both models share them, so the fusion cannot fix them.
* **The errors are concentrated in a few classes.**
  * The 9 van classes (5 % of the classes) produce 14 % of the fusion's errors. Chevrolet Express Van 2007 alone accounts for 25 errors out of its 35 test images.
  * Then come the Audi TT / TTS / S5 coupés and the Silverado pickups.
* **Many of these classes are hard to judge from the photos.**
  * Express "Van" and "Cargo Van" differ mainly in their side windows, which are invisible from the front.
  * The same photos appear in the dataset with both labels (Phase 0).

  Part of this error is probably label noise, not model failure. Checking it would need a manual relabelling of these classes, which is not done here.
* Among the random errors in [failures.png](../results/phase2/failures.png), one is a **scale model** (a toy Spyker C8), and one Dodge Sprinter with a visible Dodge badge is predicted as the Mercedes Sprinter.

### Conclusions and limits

1. Combining the two models is clearly better than either alone: +1.8 points top-1, better calibrated (lower NLL), with p < 10⁻²⁰ on the paired test.
2. The cheapest good system is **E**, at 94.0 % for about 12 ms.
3. **Localisation does not limit accuracy here.** Cropping helps the full-image ViT only by enlarging the car.

Limits:
* There is one checkpoint per model.
* The weights were fitted on the validation split that was also used to choose the checkpoints.
* The latencies are sums of measured stages. They have not been measured end to end.

### Is a crop-trained ViT worth the hour?

The oracle shows that better boxes would not help. The remaining argument for training on crops is the train/test mismatch: a ViT that has seen crops during training might gain more than +1.0 from them.

The evidence points to resolution, which is cheaper to test as part of Phase 3 (training the ViT at higher input resolution, or on crops, as one ablation axis). I'd fold it into Phase 3 rather than run it as a separate experiment.
