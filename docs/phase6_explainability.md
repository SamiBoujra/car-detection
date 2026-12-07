# Phase 6: explainability and feature analysis

Questions:
1. Which image regions do YOLO and the ViT use to recognise a car model?
2. Do the explanation methods agree, and are they *faithful*, i.e. does the model really depend on what the map highlights?
3. Are the maps stable when the image degrades?
4. How are the classes organised in each model's feature space?

No model is retrained.

## Run

```bash
python scripts/run_explain.py        # GPU, ~45 min: maps, perturbation tests, YOLO embeddings
python scripts/evaluate_explain.py   # CPU, ~2 min: results/phase6/
```

## Images

* **Random set:** 1 test image per class, 195 in total, from the clean test set (seed 1). It is used for every analysis, including stability under degradation.
* **Error set:** up to 75 test images that YOLO gets wrong and up to 75 that the ViT gets wrong (Phase 1 predictions, clean test set, seed 1). It is used to compare maps of correct and incorrect predictions.

All images are first resized to the 640 px working resolution of Phase 5. The maps, the degradations and the true boxes all live in the same pixel grid. Correct / incorrect is decided by each model's prediction on that working image.

Each model explains **its own predicted class**. For YOLO, that is the top box's class (Phase 1 protocol).

## Methods

Notation:
* f_c(x): the model's score for class c;
* for the ViT, the logit z_c;
* for YOLO, the logit of the sigmoid class score of the top anchor, logit(s_c), as in Phase 1.

### Grad-CAM and HiResCAM (YOLO)

Take a feature map A ∈ ℝ^(K×h×w), a target score f_c, and the gradient g = ∂f_c/∂A.

* **Grad-CAM** (Selvaraju et al., 2017): α_k = (1 / hw) Σ_ij g_k,ij,  M = ReLU( Σ_k α_k A_k ).
  Each channel gets ONE weight, and that channel is painted wherever it is active in the image.
* **HiResCAM** (Draelos & Carin, 2020): M_ij = ReLU( Σ_k g_k,ij A_k,ij ).
  Each location keeps its own gradient. Σ_ij M_ij (before the ReLU) is the first-order Taylor term of f_c in A, so the map is tied to the score.

Settings:
* **Target:** the logit of the top anchor's sigmoid class score, not the sigmoid itself. A sigmoid near 1 has a vanishing gradient. The logit gives the same map shape (a positive scale factor) without that problem.
* **Layer:** layer 10, the last backbone block (C2PSA, stride 32, 512 channels). It feeds all three pyramid levels through the neck, so the gradient of any anchor reaches it after the neck has mixed context.
* Both maps come from the same backward pass. Only "averaged" vs "element-wise" differs between them.

**How the layer was chosen.** This was not fixed in advance. A pilot on 24 images of the random set measured the deletion AUC (below; lower is better, random order = 0.371):

| layer | Grad-CAM | HiResCAM |
|---|---|---|
| head input of the top anchor's level (16 / 19 / 22) | 0.518 | 0.369 |
| 10 (backbone end) | 0.453 | 0.240 |
| 13 (neck, stride 16) | 0.423 | 0.228 |

* **Grad-CAM is worse than random at every layer.** The averaged channel weights describe what the class "looks like" anywhere in the image, but a detector's class score for one anchor depends on the features near that anchor. In the examples it lights up sky and road.
* **HiResCAM at the head input only marks the anchor's own neighbourhood.** The head's convolutions see a few cells, so its deletion score is at chance.
* **Choice:** layer 10, rather than layer 13, which scored about the same, because it is the single layer shared by all levels.

Because the 24 pilot images are part of the evaluated random set, the HiResCAM-vs-random result is slightly optimistic. The ordering in the pilot was large and consistent across layers.

Limitations:
* Resolution is 32 px.
* The stride-8 and stride-16 heads also receive skip connections from backbone layers 4 and 6. Evidence that reaches the score only through those paths is not in a layer-10 map.
* Both methods are first-order (linear) approximations.
* The ReLU hides evidence *against* the class.

### Attention rollout (ViT)

The attention matrices of the 12 layers are composed, accounting for the residual connections (Abnar & Zuidema, 2020):

Â_l = ½ (mean over heads of A_l) + ½ I,  rows renormalised to sum to 1;   R = Â_12 · … · Â_1

The [CLS] row of R, over the 576 patches (24 × 24), estimates how much information flows from each patch to the token that is classified.

Limitations:
* It is **class-independent**: the same map for every class.
* It ignores the value vectors and the MLPs.
* Attention weight is not importance.

It is included because the brief asks for it. **It is not used alone as evidence.**

### Gradient-weighted attention (ViT)

Rollout cannot say *which class* a region supports. Chefer, Gur & Wolf (ICCV 2021) weight each attention map by the gradient of the target logit with respect to it, and keep only the positive part:

Ā_l = mean over heads of ReLU( ∂z_c/∂A_l ⊙ A_l ),   R ← R + Ā_l R,   starting from R = I,

for l = 1 … 12. The identity term is the residual connection. The map is the [CLS] row of R over the 24 × 24 patches.

* **Class-specific:** a patch counts only if attending to it raises the logit of class c.
* **Cost:** one forward and one backward pass.

Limitations:
* It is a heuristic. No identity ties the map to the logit, unlike the completeness property of integrated gradients.
* It still ignores the MLP blocks, except through the gradients.
* The ReLU hides evidence against the class.

The deletion test below therefore decides whether it is faithful.

#### Why not integrated gradients

IG was the first choice, because it has a checkable property: completeness, Σ_i IG_i = f_c(x) − f_c(x′).

* **Definition:** IG_i = (x_i − x′_i) ∫₀¹ ∂f_c(x′ + α(x − x′))/∂x_i dα, from a grey baseline x′.
* **Check:** the relative error of the completeness identity, measured on two test images:

| steps (midpoint rule) | 16 | 64 | 256 |
|---|---|---|---|
| image 02665 | 1.17 | 1.87 | 0.46 |
| image 03593 | 1.13 | 0.47 | 0.04 |

The error does not fall steadily as the step count grows. So the integrand along the path is not smooth at this resolution: the gradient of the ViT changes sharply between neighbouring α. A map whose sum misses the logit difference by 50–190 % cannot be interpreted as an attribution.

Reaching a few percent would need about 256 or more backward passes per image, about 100 times the cost of the other methods, for every image and every degraded copy. IG was therefore dropped. The method is kept in `explain.py` for reference only.

### Occlusion sensitivity (both models)

* The working image is divided into an 8 × 8 grid. Each cell in turn is replaced by grey.
* The map is the drop of the **calibrated** probability of the predicted class: p_c(x) − p_c(x with cell k greyed). The temperatures come from Phase 2.

It is model-agnostic, so it is the only method that is **identical for both models**, and the fairest comparison between them.

Limitations:
* Grey patches are out of distribution.
* One cell at a time misses interactions between cells: two cells that are each redundant can be jointly necessary.
* The resolution is coarse (1/8 of the image).

### Faithfulness: deletion test

For a map, the 64 grid cells are ranked by their mean importance. They are then greyed **cumulatively**, most important first: 0, 4, 8, …, 64 cells. The probability of the original prediction is recorded after each step.

A faithful map makes the probability fall fast. The score is the **area under the normalised deletion curve**, mean of p_k / p_0 (lower is better).

It is compared with a **random cell order** (mean of 3 orders). A map that does no better than random says nothing about the model, however convincing it looks.

Occlusion maps are built from single-cell deletions, so their deletion score is partly circular. They are a reference, not a competitor.

### Region measures

* **Box share:** the share of the map's mass inside the true car box, compared with the box's share of the image area, which is the value for a uniform map. A ratio above 1 means the map concentrates on the car.

  This is the measurable part of "does the model use the background?".
* **Agreement between maps:** the Spearman rank correlation of two maps pooled to the 8 × 8 grid. Ties, frequent in occlusion maps, get average ranks.
  * **Reference:** the same pair of methods on two *different* images. Cars sit near the centre of most photos, so two maps can correlate without either depending on the image. Only agreement above this reference counts.
* **Stability under degradation:** the Spearman correlation between the map of the clean image and the map of the degraded image (same model, same method, 8 × 8 grid), plus the overlap (IoU) of their 16 most important cells. Three Phase 5 degradations at a level where accuracy starts to drop:
  * Gaussian PSF σ = 2 px;
  * low light, N_max = 60 e⁻;
  * JPEG quality 8.

### Parts of the car

There are no part annotations in Stanford Cars: no grille, headlight, badge or wheel boxes. So whether the models rely on these parts **can only be judged visually**, from the example maps. The reports state it that way.

Quantitative claims are limited to:
* car vs background (box share);
* faithfulness;
* agreement;
* stability.

### Feature space

* **Embeddings:**
  * ViT: the 768-d [CLS] vector fed to the classifier (exported in Phase 1).
  * YOLO: the 512-d global average of its stride-32 neck output (layer 22), the features its coarsest head reads. It is a whole-image descriptor, not a box descriptor.
* **Retrieval:** cosine nearest neighbours of each clean test image among the training images, after centring on the training mean. The features are mostly positive, so raw cosines would all be close to 1.
  * 1-NN and 10-NN (majority vote) accuracy;
  * share of the 10 neighbours with the same brand and the same body type. Body purity excludes the 16 'Unspecified' classes.
  * chance level: the purity expected if the neighbours were drawn at random from the training set.

  A good embedding puts images of the same car model close together, even without the classifier on top.
* **Projection:** PCA to 2-D, coloured by body type. scikit-learn and UMAP are not installed, and PCA is linear and deterministic, so the picture is not an artefact of a non-linear embedding's hyperparameters.

  Limitation: two components of a 512- or 768-d space show only its largest-variance directions.

### Not in this phase

"Unknown vehicles" (the brief's third group) need the out-of-distribution images of Phase 4. The same analysis can be repeated on them then.

### Statistics and figures

* All means come with 95 % percentile bootstrap intervals (2,000 resamples of images). Faithfulness against random order is paired, image by image.
* Correct vs wrong predictions are two different image groups, so they are resampled separately. The error sets are over-sampled on purpose, so "wrong" images are also harder images: a difference in the maps is a correlation, not a cause.
* **Display:** the image is dimmed where the map is low, brightness 0.15 + 0.85 · M / max M. No colour map is laid over the photo.

