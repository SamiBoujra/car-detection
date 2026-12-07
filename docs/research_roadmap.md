# Research roadmap

This roadmap follows the audit in [technical_audit.md](technical_audit.md). The existing checkpoints and results are **baselines**: they are never overwritten, and every new run writes to a new folder.

Hardware: RTX 5070 Laptop GPU with 8 GB, native Windows. The costs below are measured on this machine, not guessed:

| measured quantity | value | source |
|---|---|---|
| ViT-B/16 384 px training, batch 16 bf16 | 107 s / epoch, peak 5.33 GB | `vit_b16_384_improved/history` |
| ViT-B/16 384 px forward pass (bf16) | 5.2 ms / image | ViT evaluation |
| YOLO11s 640 px training, batch 16 | 273 s / epoch including validation; 6.06 h for 80 epochs | `yolo11s_cars/results.csv` |
| YOLO11s `predict()` (FP32, batch 1) | 11.2 ms median | `evaluate_yolo.py` |

One full test pass (8,000 images) therefore costs about **2–4 min** per model, with JPEG decoding dominating.
* 30-epoch ViT training run: about **55 min**.
* 80-epoch YOLO run: about **6 h**.

Before any long run, check the Windows power plan and that the laptop is plugged in. The first ViT run was 6× slower than expected.

## Order of work

```
Phase 1  evaluation framework ──┬─> Phase 2  hybrid architectures (C, D, E)
 (no retraining)                ├─> Phase 4  open-set / OOD (post-hoc)
                                ├─> Phase 5  robustness (evaluation)
                                ├─> Phase 6  explainability
                                └─> Phase 7  optimisation and latency
Phase 3  ablation + seeds  (retraining, after Phase 1 fixes the protocol)
Phase 8  app,  Phase 9  engineering  (in parallel, small steps)
Phase 10 report  (last)
```

**Phase 1 comes first because every later phase reuses its outputs.** These are:
* stored logits and features;
* the de-duplicated test subset;
* a correct YOLO top-k;
* one latency protocol.

## What can be done with the existing checkpoints

| Phase | Work | Retraining? | GPU cost |
|---|---|---|---|
| 1 | Re-run inference once. For the ViT, store logits and the CLS feature (768-d). For YOLO, store the per-class score vector of the top box, read from the raw head output before NMS. Do this for **val and test**. | no | ~15 min |
| 1 | Metrics: top-1/top-5 (YOLO top-5 from its score vector), brand and model-family accuracy, macro accuracy per class, NLL, Brier score, ECE with reliability diagrams, Wilson CIs, paired bootstrap and McNemar. Report every number on the full test set and on the de-duplicated test set. | no | CPU |
| 1 | Detection metrics, kept apart from classification: AP and AP50 split into a class-agnostic part (localisation) and a class-aware part, plus top-box IoU. | no | CPU |
| 1 | Latency protocol, identical for both models: same precision, warm-up, 200+ timed runs. Preprocessing, forward pass and post-processing timed separately; median, P95 and SD; throughput at batch 1/8/32; peak memory. | no | ~10 min |
| 2 | **C (sequential):** YOLO box → crop (with 0 / 10 / 20 % context margin) → the existing ViT. Plus an **oracle** version that crops with the ground-truth box. | no, but see limitation below | ~5 min per variant |
| 2 | **D (score fusion):** p = w·softmax(ViT) + (1−w)·normalised YOLO scores, or a logit-level / product rule. w and the temperatures are fitted on **val** only. | no | CPU |
| 2 | **E (adaptive):** run YOLO; call the ViT only when YOLO's margin is below a threshold τ; trace accuracy against mean latency as τ varies. | no | CPU (from stored outputs) |
| 4 | Post-hoc OOD scores: MSP, max logit, energy, Mahalanobis (class means from **train** features) and kNN in feature space. Zero-shot CLIP as a reference. | no | ~10 min + CLIP download (~600 MB) |
| 5 | Degradations at 5 severities: optical (defocus, motion blur, chromatic aberration, vignetting), sensor (Gaussian/Poisson noise, low light), digital (JPEG, resize), scene (fog, rain, occlusion). | no | about 4 h per model on the full test set, or about 1 h on a stratified 2,000-image subset (recommended) |
| 6 | Attention rollout or Grad-CAM for the ViT, Eigen-CAM for YOLO, feature-space neighbours, and confusion between sibling classes such as model years | no | minutes |
| 7 | FP16 and ONNX export, TensorRT if it installs on Windows, INT8 post-training quantisation with val calibration. Accuracy and latency are measured with the Phase 1 protocol. | no | ~1 h total |

**Limitation of C with existing weights:** the ViT was trained on full images, so a tight crop is a distribution shift. A poor result for C with the current ViT does not show that crop-then-classify is bad. That needs the crop-trained ViT below. The oracle-crop run tells us how much room there is before paying for it.

## What needs retraining

| Work | Runs | Cost | Why |
|---|---|---|---|
| ViT trained on GT crops (and evaluated on YOLO crops) | 1, then 3 seeds | ~1 h each | completes architecture C |
| Seeds for the ViT baseline | +2 | ~2 h | training variance of the main comparison |
| Seeds for YOLO | +2 | ~12 h | same; **expensive, to discuss** |
| ViT ablation: leave-one-out over the 7 changes, 3 seeds | 7 × 3 = 21 (+2 seeds of the full model, counted above) | ~20 h | attribute the 85.94 → 91.41 gain |
| ViT with aspect-preserving (letterbox) input | 3 | ~3 h | audit issue 11 |
| Degradation-aware training (Phase 5) | 1–3 | 1–3 h | only after the robustness evaluation shows where it fails |
| Held-out-class OOD protocol (train without k classes) | 1–3 | 1–3 h | the only OOD test where "unknown" means an unseen car model |

Total for everything in this table: about **40 GPU-hours** with YOLO seeds, or about 28 h without them. On a laptop that means overnight runs over 1–2 weeks. The ablation can be halved by running it at 224 px. That costs about 25 min per run, but the answer then holds at 224 px only.

## Prioritised plan

1. **Phase 1. Evaluation framework.** Builds the shared tools and fixes audit issues 1, 2, 7, 8 and 9 without retraining. Deliverables:
   * `scripts/export_predictions.py`, which writes logits, features and YOLO score vectors;
   * `src/cardetector/evaluation.py`, which holds the metrics;
   * `scripts/benchmark_latency.py`;
   * a results table on the full and the de-duplicated test sets.
2. **Phase 2. Architectures C, D and E with the existing checkpoints**, including the oracle crop. Decide whether a crop-trained ViT is worth the cost.
3. **Phase 4. Post-hoc OOD.** An OOD dataset has to be chosen first (see the questions below).
4. **Phase 5. Robustness evaluation.**
5. **Phase 3. Seeds and ablation.** Retraining starts here, once the protocol is fixed, so that every run is evaluated the same way.
6. Phases 6 and 7.
7. Phase 8 (app) and Phase 9 (CI, configs, pinned data) in small steps along the way. Phase 10 last.

## Questions for you before Phase 1 is finished

1. **Training labels.** 37 of the 39 exact duplicate groups have conflicting labels.
   * Option A: keep the training set as it is, so the baselines stay valid, and only evaluate on a de-duplicated test set.
   * Option B: also train a "cleaned" variant.

   I suggest A for now and B as a single extra experiment.
2. **OOD data.** Phase 4 needs images the models should reject. Possible sources:
   * (a) held-out classes from Stanford Cars itself; this needs retraining;
   * (b) recent cars outside 1991–2012 that you photograph or collect;
   * (c) non-car images from a public dataset.

   Each source tests a different kind of "unknown". Option (a) is the scientifically cleanest for fine-grained open-set recognition.
3. **YOLO seeds.** Is 12 extra GPU-hours acceptable? Without them, the YOLO vs ViT comparison stays conditional on one training run.
4. **Missing class.** Do you have access to an official copy of Stanford Cars? With it, the 196th class could be restored and the label conflicts checked against the original annotations.
