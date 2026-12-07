# Car model recognition: YOLO11 vs Vision Transformer

In this project I fine-tuned two models to recognise the exact model of a car in a photo, on the Stanford Cars dataset (195 classes like "BMW M3 Coupe 2012"), and compared them on the same test images.

| | YOLO11s | ViT-B/16 |
|---|---|---|
| Type | object detector (CNN) | image classifier (transformer) |
| Output | a box + a class for each car | one class for the whole image |
| Parameters | 9.5 M | 86 M |
| Pretrained on | COCO | ImageNet-21k, fine-tuned on ImageNet-1k |

I also wrote a small desktop app that runs both models on any photo. Everything was trained on my laptop (RTX 5070 Laptop GPU, 8 GB, Windows).

![Desktop app](results/figures/app_screenshot.png)

## Results

Both models use the same split: 15 % of the training images are held out for validation (seed 0). I picked the best epoch on validation and evaluated each final model on the 8,000 test images. There is one car per test image, so I can score both models as classifiers. For YOLO, the prediction is the class of its highest-scoring box (no box = wrong), and its top-5 ranks the class scores of that same box. All metrics come from one evaluation script ([docs/phase1_evaluation.md](docs/phase1_evaluation.md)).

| model | params (M) | top-1 % | top-5 % | brand % | box AP | ms / image (end-to-end) | train time (h) | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s (640 px) | 9.5 | **92.45** | **98.84** | 96.89 | 86.4 | **10.1** | 6.06 | 80 |
| ViT-B/16 (224 px, first run) | 85.9 | 85.97 | 96.53 | 92.46 | - | - | 3.75 | 20 |
| ViT-B/16 (384 px, improved) | 86.2 | 91.44 | 98.79 | **97.00** | - | 18.9 | 0.90 | 30 |

ms / image: from JPEG bytes to the final answer, batch 1, median over 300 test images, each model in its fastest precision (YOLO fp32, ViT bf16), measured with the same protocol ([results/phase1/latency.md](results/phase1/latency.md)).

![Accuracy of the three models](results/figures/model_comparison.png)

### YOLO vs ViT, image by image

![Which model is right on each test image](results/figures/agreement.png)

| | images | share |
|---|---:|---:|
| both correct | 7,060 | 88.25 % |
| only YOLO correct | 336 | 4.20 % |
| only ViT correct | 255 | 3.19 % |
| both wrong | 349 | 4.36 % |
| both wrong with the same class | 226 | 2.83 % |

What I take from this:

- YOLO is a bit better on top-1 and the difference is significant (McNemar test on the 591 images where only one model is right: chi2 = 10.83, p = 0.001). It does this with 9x fewer parameters, and it is about 2x faster end to end. My guess is that it helps to localise the car first and to see it at 640 px.
- Top-3 and top-5 are the same for both models (98.8 % top-5): when one is wrong, the right answer is almost always its 2nd or 3rd choice. (An earlier version of this README said the ViT was better at top-5; that came from counting YOLO's different boxes as guesses, which is not comparable.) Most errors across brands are the same vehicle sold under two names: Chevrolet Express / GMC Savana, Dodge / Mercedes-Benz Sprinter.
- They don't make the same mistakes, so I combined them ([docs/phase2_hybrid.md](docs/phase2_hybrid.md)). Multiplying their calibrated probabilities gives **94.2 % top-1** (+1.8 points over YOLO). Running the ViT only on the 10 % of images where YOLO is unsure keeps 94.0 % at about 12 ms per image. Giving the ViT YOLO's crop instead of the full image helps it by 1 point; the true boxes do no better than YOLO's, so finding the car is not the hard part.
- Under blur, noise and compression, YOLO breaks first: in low light it averages 47 % vs 84 % for the ViT, and it stays over-confident when it is wrong. The ViT breaks first when the car is very small, at 32 % vs 55 % at 0.3x scale ([docs/phase5_robustness.md](docs/phase5_robustness.md)).
- Both models mainly use the car, not the background: their faithful explanation maps put 81–94 % of their weight inside the car box. But they rely on different parts of it ([docs/phase6_explainability.md](docs/phase6_explainability.md)).
  - The usual Grad-CAM for YOLO turned out to be *less* faithful than greying random patches. An element-wise variant (HiResCAM) fixes this.
  - The ViT's [CLS] features alone classify 88 % of test images by nearest neighbour.
- When both are wrong, they often give the same wrong class (226 of 349). These are probably near-identical classes (same car, different year) or labelling errors, but I haven't checked them one by one.

### Examples

Random test images from each group (blue box = YOLO's best detection):

![Example predictions](results/figures/examples.png)

### Accuracy by brand

Audi, Chevrolet and Bugatti are the hardest brands for both models: they have many models that look alike. Brands with few test images (number in brackets) are noisy.

<p align="center"><img src="results/figures/accuracy_by_brand.png" width="620" alt="Top-1 accuracy by brand"></p>

### Training curves

![Training curves](results/figures/training_curves.png)

### How I improved the ViT

My first ViT run (224 px) reached 85.97 %. For the second run I changed several things at once:

- the 384 px checkpoint instead of 224 px (576 patches instead of 196)
- layer-wise learning rate decay (0.75)
- stochastic depth (0.1)
- RandAugment
- MixUp / CutMix on half of the batches
- 30 epochs instead of 20, effective batch 32 (16 x 2 with gradient accumulation)
- no weight decay on norms, biases and embeddings

This gave 91.44 %. Since I changed everything together, I can't say which change helped the most; that would need an ablation study.

### Limitations

- 41 test images are the same photo as a training or another test image, almost always with a different label. Without them, both models gain about 0.3 points and YOLO's lead is unchanged ([docs/technical_audit.md](docs/technical_audit.md)).
- The dataset copy has 195 of the 196 official classes, so the numbers are not directly comparable with published Stanford Cars results.
- The first ViT run was much slower per epoch than the second one (674 s vs 107 s) even with smaller images. I think the laptop was in a power-saving state, so that training time is not meaningful.
- Each result comes from a single run (one seed).

## Desktop app

`app/car_detector_app.py` opens a window where you can open or drop a photo:

- YOLO (blue) draws its boxes and lists its detections
- the ViT (violet) shows its top-5
- both show the brand, country, body type and year of their answer
- a verdict says if the models agree, agree only on the brand, or disagree
- the image can be zoomed (fit, 100 %, mouse wheel) and panned
- "Models" lets you load other weights

Both models only know the 195 classes of the dataset (mostly cars from 1991 to 2012), so a recent car will still get one of these names, and it will be wrong.

## Project structure

```
src/cardetector/          shared code
    cars_meta.py              class name -> make / model / body / year / country
    dataset.py                COCO-format dataset loader
    detector.py               YOLO wrapper used for evaluation
    inference.py              runs the detector on a dataset, with timing
    metrics.py                box AP (pycocotools), precision / recall
    evaluation.py             classification metrics, calibration, confidence intervals, McNemar
    models.py                 loads both models for evaluation (YOLO with its per-class scores)
    duplicates.py             test images that duplicate another photo
    explain.py                Grad-CAM / HiResCAM, attention maps, occlusion, deletion test
    env.py                    logging, software versions
scripts/                  in the order I run them
    prepare_dataset.py        parquet files -> images + COCO annotations
    make_splits.py            train / val split + YOLO folder layout
    analyze_dataset.py        dataset statistics
    train_yolo.py             fine-tune YOLO11s
    evaluate_yolo.py          box AP and timings on the test set
    analyze_yolo_results.py   YOLO results by brand / country / body type
    train_vit.py              fine-tune ViT-B/16
    compare_models.py         comparison table, agreement, McNemar test
    make_figures.py           the figures in results/figures/
    audit_dataset.py          dataset checks: counts, splits, duplicates, boxes, labels
    audit_results.py          re-checks the reported results from the saved predictions
    export_predictions.py     runs every model once, saves logits / scores / features
    evaluate_models.py        same metrics for every model (results/phase1/)
    benchmark_latency.py      latency and throughput, same protocol for both models
    run_explain.py            explanation maps, deletion tests, YOLO embeddings (results via evaluate_explain.py)
docs/                     audit, research roadmap, evaluation method
app/car_detector_app.py   desktop app (PySide6)
results/figures/          figures
results/data/             metrics and training histories (JSON / CSV)
results/audit/, phase1/   audit and evaluation outputs
tests/                    unit tests
```

`data/` and `outputs/` (images, weights, raw predictions) are not in the repo; the scripts recreate them.

## How to run

```bash
git clone https://github.com/SamiBoujra/car-detection.git
cd car-detection
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
```

Download the parquet files of the Hugging Face dataset `naufalso/stanford_cars` into `data/stanford_cars/parquet/`, then run:

```bash
python scripts/prepare_dataset.py
python scripts/make_splits.py
python scripts/analyze_dataset.py
python scripts/train_yolo.py
python scripts/evaluate_yolo.py
python scripts/analyze_yolo_results.py
python scripts/train_vit.py
python scripts/compare_models.py
python scripts/make_figures.py
python app/car_detector_app.py
pytest
```

The settings of each script are at the top of the file. Each run saves its settings and the library versions next to its results. I used Python 3.11.9, PyTorch 2.14.1 (CUDA 13.0), transformers 5.25.1 and Ultralytics 8.4.226.

## Notes

- The official Stanford Cars download links are down, so I used the Hugging Face mirror. It is missing about 41 images per split compared with the original dataset.
- With transformers 5.x I had to set `USE_HUB_KERNELS=NO`; otherwise the library contacts the Hub at every `train()` / `eval()` call and long runs can crash with HTTP 429 errors.
- Ultralytics (YOLO11) is under the AGPL-3.0 licence. Stanford Cars is for non-commercial research use only.
