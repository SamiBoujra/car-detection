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


## Results

Full tables: [results/phase6/metrics.md](../results/phase6/metrics.md).
* Images: 195 random (1 per class), plus 75 YOLO errors and 75 ViT errors.
* Intervals are 95 % bootstrap.

![Example maps](../results/phase6/gallery.png)

### 1. Faithfulness

![Deletion curves](../results/phase6/deletion.png)

Deletion AUC on the random set (lower = the map finds what the prediction depends on):

| model | method | AUC | vs random order | better than random on |
|---|---|---|---|---|
| YOLO | random order | 0.393 | | |
| | Grad-CAM | 0.492 | **+0.100** [0.075, 0.125] | 28 % of images |
| | HiResCAM | 0.272 | −0.121 [−0.138, −0.103] | 83 % |
| | occlusion (reference) | 0.207 | −0.186 | 89 % |
| ViT | random order | 0.555 | | |
| | rollout | 0.241 | −0.313 | 98 % |
| | grad-attention | **0.183** | −0.372 [−0.389, −0.354] | 99 % |
| | occlusion (reference) | 0.236 | −0.318 | 97 % |

* **Grad-CAM on YOLO is worse than a random cell order** on 195 images, not only in the 24-image pilot. Its maps put 35 % of their mass inside the car box, which covers 55 % of the image: less than a uniform map would. Ten of its maps are entirely zero after the ReLU.
  * This is a failure of the method for a single-anchor detection score, not a property of the model. The element-wise HiResCAM at the same layer, from the same gradient, is faithful.
  * Practical lesson: Grad-CAM pictures of a detector's classification should not be trusted without a deletion test.
* **Every other map beats random order** on most images. The best is the ViT's gradient-weighted attention.
* **The occlusion maps** rank the first few cells best, as expected, since they are built from single-cell deletions. After about 20 % of the image is greyed, their curves flatten: cells that matter only *together* are ranked low by a one-cell-at-a-time map.
* **The random-order baselines differ:** 0.39 for YOLO, 0.56 for the ViT. Greying random patches destroys YOLO's prediction about twice as fast. Its evidence is less redundant, or grey patches disturb it more; the test cannot separate the two. This matches Phase 5, where YOLO was the less robust model to local corruptions. AUCs are therefore compared **within** a model, against its own random order, not across models.

### 2. Car or background?

The true box covers on average 55 % of the working image.

| map | mass inside the box |
|---|---|
| YOLO HiResCAM | 0.94 |
| YOLO occlusion | 0.85 |
| ViT occlusion | 0.84 |
| ViT grad-attention | 0.81 |
| ViT rollout | 0.65 |
| YOLO Grad-CAM | 0.35 |

* **Both models rely mainly on the car.** All faithful maps put 81–94 % of their mass inside the box, 26–39 points above a uniform map.
* **Rollout spreads over the background** (+9 points only). It is class-independent: it shows where the [CLS] token gathers information, not what decides the class.
* **Limit:** the box is a rectangle, so "inside" still includes some road and sky. The measure can show reliance on distant background, not on the pixels next to the car.

### 3. Do the methods agree?

Spearman correlation on the 8 × 8 grid, same image vs **different images** (shared layout only):

| pair | same image | different images |
|---|---|---|
| ViT rollout vs ViT grad-attention | 0.77 | 0.43 |
| YOLO HiResCAM vs ViT grad-attention | 0.55 | 0.45 |
| ViT grad-attention vs ViT occlusion | 0.29 | 0.14 |
| YOLO HiResCAM vs YOLO occlusion | 0.26 | 0.18 |
| YOLO occlusion vs ViT occlusion | 0.11 | 0.05 |
| YOLO Grad-CAM vs YOLO occlusion | −0.02 | −0.06 |

* **Agreement is low once layout is removed.** A large part of every raw correlation comes from the cars being in the middle of the photos.
* **Within a model,** gradient maps and occlusion agree only weakly (+0.08 to +0.15 above the reference). Different methods answer different questions: local sensitivity vs the effect of removing a region. One map alone is therefore not "the" explanation.
* **Across models,** the two occlusion maps (the only identical method) agree barely above layout (0.11 vs 0.05). Within the car, **YOLO and the ViT depend on different regions.** This is consistent with Phase 2, where their errors were complementary and their fusion gained 1.8 points. It is consistent with that finding, but does not prove a cause.

### 4. Stability under degradation

![Stability](../results/phase6/stability.png)

Spearman between the clean map and the degraded map, same target class:

| method | Gaussian PSF σ=2 | low light 60 e⁻ | JPEG q=8 |
|---|---|---|---|
| YOLO HiResCAM | 0.77 | 0.67 | 0.76 |
| YOLO occlusion | 0.40 | 0.23 | 0.34 |
| ViT grad-attention | 0.95 | 0.91 | 0.92 |
| ViT occlusion | 0.59 | 0.55 | 0.54 |

Share of predictions that change:

| | Gaussian PSF | low light | JPEG |
|---|---|---|---|
| YOLO | 14 % | 48 % | 21 % |
| ViT | 9 % | 9 % | 11 % |

* **The ViT's evidence barely moves when the image degrades.** YOLO's evidence is reorganised, most of all by low-light noise. This is the same ordering as the accuracy results of Phase 5. YOLO's errors under noise are therefore not a mere drop in confidence: the regions that support its decision change.
* **Occlusion maps are the least stable for both models.** They measure probability *drops*, and these shrink and reshuffle when the degraded image is already less confident.
* **Caution:** stability is necessary, not sufficient. A map that ignored the image would be perfectly stable. Rollout is the most stable map of all (0.94–0.97) and also the least class-specific.

### 5. Correct vs wrong predictions

Difference correct − wrong in "deletion AUC minus random" (negative = maps more faithful on correct predictions):

| model | method | difference |
|---|---|---|
| ViT | grad-attention | −0.052 [−0.084, −0.017] |
| ViT | rollout | −0.043 [−0.076, −0.007] |
| YOLO | HiResCAM | −0.019 [−0.050, +0.010] |
| YOLO | occlusion | −0.003 [−0.033, +0.029] |

* The raw AUC is not used: it is confounded by p_0, which is lower for wrong predictions.
* **Map share inside the car box:** no difference larger than 3 points for any method.
* **Wrong predictions are not explained by the models looking at the background.** They look at the car as much as when they are right.
  * The gallery's errors are sibling classes: Audi TTS Coupe vs TT Hatchback; Silverado 2500HD Regular Cab vs 1500 Hybrid Crew Cab; Audi R8 vs Bugatti Veyron on a dark, low-contrast photo.
  * This fits the Phase 1 picture: errors are fine-grained confusions, not localisation failures. Phase 2 found the same, since true boxes did not help.
* For the ViT, the maps of wrong predictions are slightly less faithful: the decision rests less on any one region.
* **Caveat:** the error images were over-sampled and are harder images, so these are correlations.

**Parts of the car (visual only, no part annotations):**
* Faithful maps often light up headlights and the grille / badge area (gallery rows 1, 2, 4), and the tail-light for the pick-up seen from the back.
* This cannot be quantified with Stanford Cars.

### 6. Feature space

Nearest training images of each clean test image (7,959 queries, 6,888 training images):

| embedding | 1-NN | 10-NN vote | same brand in 10 NN | same body type in 10 NN |
|---|---|---|---|---|
| ViT [CLS], 768-d | **88.0 %** [87.3, 88.7] | 89.8 % | 0.90 | 0.92 |
| YOLO layer-22 global average, 512-d | 53.9 % [52.8, 55.0] | 57.3 % | 0.45 | 0.57 |
| chance | 0.5 % | | 0.05 | 0.15 |

![PCA](../results/phase6/pca.png)

![Retrieval](../results/phase6/retrieval.png)

* **The ViT's [CLS] space is almost class-separable on its own.** Nearest-neighbour search reaches 88.0 %, against 91.4 % for its trained linear head. Neighbours share the brand 90 % and the body type 92 % of the time.
  * The first two principal components carry only 3 % of the variance each. Even so, they order body types from coupés and convertibles to SUVs, vans and pick-ups.
* **YOLO's pooled feature is far above chance but much weaker.**
  * Its first two components (33 % of the variance) show no body-type structure at all.
  * In the retrieval examples its neighbours share the **scene** more than the model: a studio shot retrieves other studio shots of other sedans, and a parking-lot photo retrieves parking lots.
  * **This is not a fair verdict on YOLO's representation.** YOLO classifies from the features *at one anchor*, after its classification convolutions. An average over the whole image, background included, is not what its classifier reads. The result shows that YOLO's class information is **local**, while a large share of the variance of its whole-image features is scene and pose.
  * A per-box descriptor (features pooled inside the predicted box) would be the right comparison. It needs another GPU pass and was not run.

### Summary

1. **Use the deletion test before trusting any map.** Standard Grad-CAM, the most common choice for YOLO, is worse than random here. HiResCAM, from the same gradient, is faithful.
2. **Both models rely on the car, not the background.** Their errors happen while looking at the car: fine-grained confusions, not shortcut learning that this test can detect.
3. **YOLO and the ViT depend on different parts of the car.** This is consistent with their complementary errors (Phase 2).
4. **Under noise, YOLO's evidence moves and its predictions change**, while the ViT's stays put. This is the same ordering as Phase 5.
5. **The ViT's embedding is nearly a classifier on its own** (88 % 1-NN). YOLO's whole-image feature mostly encodes the scene.

### Limitations

* The maps are evaluated at an 8 × 8 cell resolution, with grey as the deletion value. Grey patches are out of distribution, so part of any probability drop is the reaction to an unusual patch.
* The HiResCAM layer was chosen on 24 images that are part of the random set.
* There are no part annotations, so no quantitative claims about parts.
* The random set has one image per class (195), so per-class statements are not possible.
* "Unknown vehicles" are deferred to Phase 4.
