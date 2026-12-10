# MLOps upgrade: inspection, baseline and roadmap

Branch: `mlops`, created from `main` at `34fd881`. Nothing on `main` changes until the branch is reviewed and merged.

## 1. What exists

| component in the brief | existing code | state |
|---|---|---|
| data ingestion / preprocessing | `scripts/prepare_dataset.py` (parquet → images + COCO JSON), `make_splits.py` | works; paths and settings in script headers |
| dataset management | `src/cardetector/dataset.py`, `duplicates.py`, `cars_meta.py`, `audit_dataset.py` | works; no data versioning |
| training | `scripts/train_yolo.py`, `scripts/train_vit.py` | works; seeds set (0); settings in script headers |
| evaluation | `export_predictions.py` → `evaluate_models.py`; `src/cardetector/evaluation.py` | works, unit-tested |
| calibration | `evaluation.fit_temperature`; fitted values stored in `results/phase2/metrics.json` | works; no standalone calibration artifact |
| hybrid / adaptive inference | `src/cardetector/fusion.py`; offline evaluation in `evaluate_hybrids.py` | **offline only**: there is no online predictor that runs D or E on a new image |
| robustness | `src/cardetector/degradations.py`, `run_robustness.py`, `evaluate_robustness.py` | works |
| explainability | `src/cardetector/explain.py`, `run_explain.py`, `evaluate_explain.py` | works |
| latency benchmark | `scripts/benchmark_latency.py` | works (model only, no service) |
| deployment / API / monitoring | – | **missing** |
| UI | `app/car_detector_app.py` (PySide6) | works; has its **own copy** of the ViT loader |
| tests | 38 pytest unit tests, CPU, no data | no integration, regression or CI |
| configuration | about 200 `UPPER_CASE` constants spread over 22 scripts | no YAML, no validation |
| logging | `print` + `env.py` (environment snapshot) | not structured |

Duplication to remove before adding anything:
* the app reimplements `load_vit`;
* YOLO is wrapped three times: `detector.py` for box AP, `models.YoloScores` for evaluation, `explain.YoloExplainer` for gradients.

The production path needs **one** predictor. It should reuse `models.py` and `fusion.py`, and load the calibration parameters from a file instead of from `results/phase2/metrics.json`.

## 2. Environment (checked 10 December 2026)

| item | value |
|---|---|
| GPU | RTX 5070 Laptop, 8 GB, driver 617.71 |
| Python / PyTorch | 3.11.9 / 2.14.1 + CUDA 13.0, GPU available |
| OS | Windows 11, **WSL2 not installed** |
| Docker, Compose, kubectl, kind, minikube, helm | **not installed** |
| MLflow, DVC, FastAPI, uvicorn, prometheus-client, ruff, onnx | not installed (pip) |
| disk C: | **32 GB free** of 476 GB |
| data / outputs | `data/` 3.8 GB, `outputs/` 0.9 GB (weights 19 MB + 330 MB) |

Consequences:
* **Phases 6 and 7 (Docker, Compose, Kubernetes) cannot run on this machine yet.** They need WSL2 and Docker Desktop, which require administrator rights and a reboot. Until then, container work can only be checked by building the images in GitHub Actions. Nothing will be reported as deployed or measured without a real run.
* **A CUDA PyTorch image is about 8–10 GB.** With 32 GB free, the CPU image comes first.
* **DVC must not copy the data.** Its cache uses hard links on the same drive. A local DVC remote on C: would add another 4.7 GB, so it is better on another drive.

## 3. Baseline: verified results the upgrade must not degrade

Every value comes from a committed results file. Regression tests will read their thresholds from `configs/baseline.yaml` (Step E), not from numbers typed into the tests.

| quantity | value | source |
|---|---|---|
| YOLO11s top-1 / top-5 (8,000 test images) | 92.45 % / 98.84 % | `results/phase1/metrics.json` |
| ViT-B/16 384 top-1 / top-5 | 91.41 % / 98.79 % | same |
| ECE after temperature scaling, YOLO / ViT | 1.74 % / 1.98 % | same |
| temperatures fitted on val, T_A / T_B | 1.596 / 0.566 | `results/phase2/metrics.json` |
| log-linear fusion D (w = 0.56, T_D = 0.966), top-1 | 94.21 % | same |
| adaptive E (small margin, τ from val), top-1 / share sent to the ViT | 94.04 % / 10.2 % | same |
| latency, batch 1, end-to-end median / P95: YOLO fp32, ViT bf16 | 10.1 / 15.8 ms, 18.9 / 31.5 ms | `results/phase1/latency.json` |
| robustness mean accuracy, e.g. low light YOLO / ViT | 46.5 % / 84.0 % | `results/phase5/robustness.csv` |

Reproduction check: `scripts/make_report_figures.py` recomputes the top-1 of A, B, D and E from the stored predictions and stops if a value differs from the files above.

## 4. Design decisions

1. **Additive, not a rewrite.**
   * The research scripts keep working.
   * New code goes in `src/cardetector/` subpackages: `config`, `serving`, `tracking`, `monitoring`.
   * A script's settings block becomes the default of its YAML config, so `python scripts/x.py` behaves exactly as before.
2. **One online predictor, `cardetector.serving.Predictor`,** with strategies `yolo`, `vit`, `fusion` and `adaptive`:
   * it reuses `models.YoloScores`, `models.load_vit` and `fusion.loglinear_logits`;
   * its parameters come from a versioned **calibration artifact**, `calibration.json`: temperatures, w, T_D and τ, with the commit and data version they were fitted on;
   * the API, the app and the tests all use it.

   Acceptance test: on the stored test predictions it must reproduce 94.21 % and 94.04 % exactly.
3. **MLflow:**
   * Local backend first: SQLite plus a local artifact folder, launched with one command.
   * PostgreSQL only in Docker Compose (Step F).
   * Historical results are imported as runs tagged `source=imported`, with the results file, its git commit and the checkpoint hash. New runs are tagged `source=executed`.
   * Registry: the hybrid system is registered as one model, with aliases `champion` and `challenger`. A YAML promotion policy sets minimum accuracy, maximum ECE, maximum latency and minimum robustness, and an explicit command promotes or rolls back.
4. **DVC:**
   * Tracks `data/stanford_cars`, the splits, the class mapping, the two checkpoints, `calibration.json` and the evaluation outputs.
   * The pipeline wraps the existing scripts.
   * The two **training stages are `frozen`**, so `dvc repro` never retrains unless you ask it to.
5. **CI (GitHub Actions):**
   * Runs on CPU, without the dataset or the real weights: ruff, unit tests, API tests against a predictor with tiny random-weight models, `pip-audit`, Docker build and Trivy scan.
   * GPU benchmarks and regression tests on the real checkpoints run locally, with `pytest -m gpu`.
6. **Dependencies:** optional groups in `pyproject.toml`, so the research install stays as it is.
   * `[serve]`: fastapi, uvicorn, python-multipart, prometheus-client.
   * `[mlops]`: mlflow, dvc.
   * `[dev]`: ruff, pytest-cov, pip-audit.

## 5. Order of work

Each step ends with commands for you to run, and I wait for the results before the next.

| step | brief phase | content | needs |
|---|---|---|---|
| A | 1 | YAML configs + pydantic validation, structured (JSON) logging, seeding, device selection, the `Predictor` and calibration artifact, app switched to the shared loader; reproduces 94.21 / 94.04 % | nothing new |
| B | 2 | MLflow tracking + import of historical results + registry, aliases, promotion policy | `pip install mlflow` |
| C | 3 | DVC: `dvc add` of data and weights, `dvc.yaml` pipeline with frozen training, local remote | `pip install dvc`, remote location |
| D | 5 | FastAPI service: health, ready, model info, predict (single and batch, by strategy), Prometheus `/metrics`, API vs model latency benchmark | `pip install fastapi uvicorn ...` |
| E | 4 | unit, integration and regression tests, GitHub Actions workflows | nothing new; push of the branch |
| F | 6 + 8 | CPU and GPU Dockerfiles, Compose with API + MLflow + PostgreSQL + Prometheus + Grafana, dashboards | **WSL2 + Docker Desktop**, disk space |
| G | 7 | kind cluster: Deployment, Service, ConfigMap, HPA, probes; load test with measured numbers | Docker, kind, kubectl |

The brief received is cut off in Phase 8 ("GPU usage when available. GPU…"). Phases after that are not planned yet.

## 6. Decisions needed

1. **Docker:** install WSL2 and Docker Desktop (administrator rights and a reboot), and free some disk space. Without them, Steps F and G stop at files checked only in CI.
2. **DVC remote:** a folder on another drive, or C: if you accept about 4.7 GB more.
3. **Publishing:** push the `mlops` branch to GitHub so the workflows run, and later publish images to GHCR. Both are public actions; they will only happen on your go-ahead.
