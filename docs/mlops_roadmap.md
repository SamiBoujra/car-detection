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

## 6. Decisions (10 December 2026)

1. **Docker:** you install WSL2 and Docker Desktop and free disk space before Step F. Steps A–E come first and need no Docker.
2. **DVC remote:** a local folder on C:, `C:/dvc-remote/car-detection`, about 4.7 GB. A cloud remote can be configured later.
3. **Publishing:** the `mlops` branch is pushed to GitHub after each step. Publishing images to GHCR will be asked separately.

## 7. Step A: done (10 December 2026)

### What was added

| file | role |
|---|---|
| `configs/serving.yaml` | the one configuration of the production path: models, device, calibration file, default strategy, logging |
| `src/cardetector/config.py` | loads the YAML, applies `CARDET__SECTION__KEY` environment overrides, validates everything with pydantic (unknown keys, wrong types and invalid values fail at start-up) |
| `src/cardetector/env.py` | `setup_logging(json_format=True)`: one JSON object per log line, extra fields included; the plain format of the research scripts is unchanged |
| `src/cardetector/reproducibility.py` | `seed_everything`, `resolve_device` ("auto" falls back to CPU, "cuda" without a GPU is an error), SHA-256 of files, git commit of a file |
| `src/cardetector/serving/strategies.py` | the four decision rules (yolo, vit, fusion, adaptive) as pure NumPy functions, shared by the online and offline paths |
| `src/cardetector/serving/artifacts.py` | `Calibration` and `ClassMap`: versioned JSON artifacts with validation |
| `src/cardetector/serving/predictor.py` | `Predictor`: loads both models once with the evaluation loaders, checks that the weights are those the calibration was fitted for, warms up, and returns a structured `Prediction` (label, calibrated confidence, top-k, strategy, routing decision, box, stage timings, class metadata) |
| `scripts/build_artifacts.py` | writes `artifacts/calibration.json` and `artifacts/class_map.json` from the Phase 2 results, with provenance; refuses to write them unless the replay reproduces the published numbers |
| `scripts/predict.py` | command line: `python scripts/predict.py car.jpg --strategy adaptive`, JSON output |
| `app/car_detector_app.py` | now uses the shared ViT loader instead of its own copy (output unchanged) |
| `tests/test_config.py`, `tests/test_serving.py` | 14 CPU tests: validation, overrides, decision rules with known answers, artifacts |
| `tests/test_serving_gpu.py` | online Predictor against the stored offline predictions, `pytest -m gpu` |

The research scripts and their settings blocks are unchanged.

### Checks (all run on 10 December 2026)

1. **Replay of the stored test predictions through the production decision code** (`scripts/build_artifacts.py`):

   | strategy | replay | published | ViT called |
   |---|---|---|---|
   | yolo | 92.45 % | 92.45 % | |
   | vit | 91.41 % | 91.41 % | |
   | fusion | 94.21 % | 94.21 % | |
   | adaptive | 94.04 % | 94.04 % | 10.22 % of images |

2. **Online Predictor on 200 real test images** (`pytest -m gpu`): the four strategies give the same class as the offline evaluation on **200 / 200** images, and the adaptive routing is the same on 200 / 200.
3. **CPU:** `--device cpu` runs end to end. The ViT in fp32 on the CPU gives 0.3063 instead of 0.3069 in bf16 on the GPU for the same class.
4. **Unit tests:** 52 pass on CPU, without data or weights.

### Not done in Step A

* Single-call timings printed by `predict.py` (40–100 ms) are cold calls after a 2-image warm-up. They are not a latency measurement. Model and API latency are measured in Step D.
* The research scripts still use their settings blocks; their parameters move to `params.yaml` with the DVC pipeline (Step C).
* `load_vit` still reads the ViT architecture through `AutoConfig.from_pretrained`, which needs the Hugging Face cache (or network) once. To be fixed for containers (Step F).


## 8. Step B: done (10 December 2026)

### What was added

| file | role |
|---|---|
| `configs/mlflow.yaml` | tracking database, artifact folder, experiment names, registry aliases, promotion policy |
| `src/cardetector/config.py` | `MlflowConfig`, `PromotionPolicy`, `load_mlflow_config` (environment overrides `CARDET_MLFLOW__KEY`) |
| `src/cardetector/tracking.py` | experiments, standard run tags (source, git commit, uncommitted changes, dataset version, source files), idempotent import runs |
| `src/cardetector/registry.py` | the hybrid system as one MLflow pyfunc model (YOLO weights + ViT run + calibration + class map + serving settings, around `Predictor`); `check_policy`, `promote`, `rollback`, `versions`, `compare` |
| `scripts/mlflow_import_history.py` | imports the existing results into MLflow, without re-computing them |
| `scripts/model_registry.py` | `register`, `list`, `compare`, `promote`, `rollback`, `load-test` |
| `scripts/build_artifacts.py` | now also records each build as an MLflow run |
| `tests/test_registry.py` | 12 CPU tests: every policy rule, promotion, refusal, forced promotion, rollback, on a temporary store |

MLflow stores its data in `mlflow.db` (SQLite) and `mlartifacts/`; both are ignored by Git and can be rebuilt with the two commands below.

### Tracking: two kinds of run

Every run carries the tag `source`:

* `imported`: results that already existed, read from the committed results files. The tags `source_files` and `source_commit` name the files and their last commit, so every number in MLflow can be traced to a committed file. Running the import again skips the runs already imported.
* `executed`: something run with MLflow active (the build of the serving artifacts, a registration).

| experiment | runs | content |
|---|---|---|
| yolo | 1 | training settings, 80 epochs of curves, test top-1/3/5, F1, brand accuracy, NLL / Brier / ECE before and after scaling, temperature, latency fp32 and fp16, throughput, GPU memory, box AP, model size, per-class table, confusion matrix |
| vit | 2 | the same for ViT-B/16 224 and 384 (latency for 384 only, as in Phase 1) |
| calibration | 3 + 1 | temperature scaling per model; the build of `artifacts/` (replayed top-1 per strategy) |
| hybrid | 18 | every Phase 2 crop and fusion variant, the agreement analysis |
| adaptive | 1 | architecture E, its threshold and its operating points |
| robustness | 21 | one run per degradation, metrics per severity (MLflow step = severity), and the summary figures |
| explainability | 1 | Phase 6 metrics |
| registry | 1 | the registration of version 1 |

The confusion matrices are the only derived files: they are counted from the stored Phase 1 predictions.

### Registry

The registered model `car-recognizer` is the whole hybrid system, because the calibration only holds for the weights it was fitted on. Aliases:

* `champion`: what production loads (`models:/car-recognizer@champion`);
* `challenger`: the newest registered version;
* `previous`: the champion before the last promotion, the target of a rollback.

A version carries the four metrics the policy reads. Each metric records its source as a tag:

| metric | version 1 | source | policy |
|---|---|---|---|
| top-1 (adaptive) | 0.9404 | replay of the stored test predictions, calibration f34c1fb6 | ≥ 0.935 |
| ECE | 0.0156 | `results/phase2/metrics.json` | ≤ 0.03 |
| latency, ms | 12.0 | Phase 2 estimate from Phase 1 stage timings (not an end-to-end measurement) | ≤ 15 |
| robustness top-1 | 0.858 | mean over the 95 degraded conditions of `results/phase5/robustness.csv` | ≥ 0.80 |
| top-1 vs champion | | | drop ≤ 0.002 |

Rules:

* A missing metric fails its rule.
* `register` refuses weights whose checksums differ from those the results were computed for, so retrained weights must be evaluated before they can be registered.
* A promotion that fails the policy is refused, unless it is forced, and a forced promotion needs a written reason. The reason and the failed rules are stored as tags on the version.

### Checks (10 December 2026)

1. The import gives 47 runs. A second run imports nothing (0 new runs). Spot checks against the published values: YOLO top-1 0.9245, T 1.5959, latency 10.06 ms, box AP 0.8638; ViT 384 top-1 0.9141; D 0.9421; E 0.9404, ViT share 0.1022, τ −0.72359.
2. `build_artifacts.py` replays the four strategies exactly. It writes the same `artifacts/` as before (version f34c1fb6, no change in Git) and logs one MLflow run.
3. Version 1 was registered and promoted (four rules passed). A rollback with no previous version is refused.
4. `load-test` loads `models:/car-recognizer@champion` the way a consumer would and predicts three test images. The label and confidence match the in-process `Predictor` on 3 / 3.
5. 64 CPU tests pass (52 + 12).

### Commands

```
python scripts/mlflow_import_history.py          # once (about 10 s); safe to repeat
python scripts/build_artifacts.py                 # rebuild + log artifacts/
python scripts/model_registry.py register         # new version (alias challenger)
python scripts/model_registry.py promote 1
python scripts/model_registry.py list
python scripts/model_registry.py load-test
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1   # UI at http://127.0.0.1:5000
```

### Limits

* Each registered version holds a copy of both weight files (about 350 MB), as needed for a self-contained model.
* The latency in the policy is the Phase 2 estimate. Step D replaces it with a measured end-to-end value of the service.
* Rollback and the champion regression rule are tested on dummy models. On the real store there is a single version, because a second version of the same weights would only duplicate 350 MB.
* On Windows, start the MLflow server with `--workers 1`: with the default 4 worker processes, sharing the socket fails for one of them (WinError 10022) and it is restarted.
* The pyfunc model still needs the Hugging Face cache for the ViT architecture (see Step A); fixed in Step F.
* The research training scripts do not log to MLflow while they run. Their results enter MLflow through the import. Live logging is added to them when they are next run (Phase 3), not by re-training now.

## 9. Step C: done (10 December 2026)

### What was added

| file | role |
|---|---|
| `params.yaml` | the experiment parameters of every pipeline script (splits, training, evaluation, robustness, explanations), with the values of the reported runs |
| `src/cardetector/params.py` | `load_params(stage)`: each script's settings block reads its section, so "Run Python File" and `dvc repro` use the same values |
| `dvc.yaml` | the pipeline: 17 stages from the raw dataset to the README figures |
| `dvc.lock` | the hash of every dependency, parameter and output of each stage (written by DVC) |
| `dataset.dvc` | the raw dataset (4 parquet files, 1.97 GB), the only input of the pipeline |
| `vit_b16_224_run.dvc` | the first ViT run (224 px), kept for Phase 1; the training script now describes the 384 px run |
| `.dvc/config` | remote `local` = `C:/dvc-remote/car-detection` |
| `tests/test_pipeline.py` | 51 CPU checks that dvc.yaml, params.yaml and the scripts agree |

The constants that moved to `params.yaml` were checked against the script values before each replacement (40 values, all identical). The training settings rebuilt from `params.yaml` equal those recorded with the trained models (`run_info.json`, `test_metrics.json`). Machine settings (workers, inference batch size, quick-check limits) stay in the scripts because they do not change the results.

### Pipeline

```
dataset.dvc -> prepare -> splits -> audit
                               -> train_yolo*, train_vit* -> export_predictions* -> evaluate_models (Phase 1)
                                                         -> benchmark_latency*, roi_classification* -> evaluate_hybrids (Phase 2)
                                                         -> build_artifacts (serving calibration)
                                                         -> run_robustness* -> evaluate_robustness (Phase 5)
                                                         -> run_explain* -> evaluate_explain (Phase 6)
                                                         -> report_figures
```

The stages marked * use the GPU and are **frozen**: `dvc repro` never runs them, so training is never repeated by accident. Re-running one is deliberate: `dvc unfreeze train_vit` then `dvc repro train_vit`.

What is stored where:

| what | where |
|---|---|
| raw dataset, weights, predictions, per-image intermediate files (2.8 GB) | DVC cache `.dvc/cache` + remote `C:/dvc-remote/car-detection` |
| JPEG images, annotations, YOLO layout | not stored: re-created from the parquet files by `prepare` and `splits` (about 4 minutes) |
| `results/`, `artifacts/` | Git, as before; DVC only records their hash (`cache: false`) |

### How the existing results were recorded

The outputs already on disk were recorded with `dvc commit`, without running anything. To check that the recorded outputs really come from the current code, every non-frozen stage was then forced to run again (`dvc repro -f -s <stage>`, 10 minutes, CPU). This included deleting and rebuilding all images from the parquet files.

* The images, annotations and splits rebuilt from the raw data have the same hashes.
* No file in `results/` or `artifacts/` changed (Git shows no difference): audit, Phase 1, Phase 2, serving artifacts, Phase 5, Phase 6, README figures.
* `dvc.lock` is identical before and after.
* The serving replay again gives 92.45 / 91.41 / 94.21 / 94.04 %, with the ViT called on 10.22 % of images.

The frozen stages (training and GPU inference) were not re-run. Their outputs are the files that produced the reported results, recorded as they are.

### Other changes

* `build_artifacts.py` keeps the build date of `artifacts/calibration.json` when nothing else changed, so a rebuild is byte-identical.
* MLflow runs get the tag `dvc_dataset` (the DVC hash of the raw dataset).

### Commands

```
dvc status                 # what is out of date
dvc repro                  # re-run what is out of date (never the frozen GPU stages)
dvc dag                    # the graph
dvc metrics show           # headline metrics of Phases 1, 2, 6
dvc params diff            # parameters changed since the last commit
dvc push                   # copy data / weights / predictions to C:/dvc-remote/car-detection
dvc pull                   # restore them (new clone, other machine)
```

### Limits

* The remote is a folder on the same disk: it protects against deleted or overwritten files, not against a disk failure. Another remote (external disk, cloud bucket) can be added with `dvc remote add`.
* `data.yaml` written by `make_splits.py` contains the absolute dataset path, so on another machine `dvc status` reports `splits` as changed until it is re-run (a few seconds).
* Auxiliary scripts outside the pipeline (dataset analysis, YOLO box evaluation, old comparison and figure scripts) keep their settings blocks; their outputs stay in Git.
* DVC stores the data under `.dvc/cache` (2.8 GB) and the remote (2.8 GB). Free space on C: went from 31 GB to 25 GB.
