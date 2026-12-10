"""Import the existing, already-reported results into MLflow as runs tagged source=imported (CPU, ~1 min).

HOW TO RUN: click "Run Python File" in VS Code. Safe to run again: runs already imported are skipped
(set FORCE = True to replace them). Nothing is re-computed except one derived file: the 195 x 195
confusion matrices, counted from the stored Phase 1 predictions.

Every imported run records the results files it was read from and their last git commit, so each number
in MLflow can be traced to a committed file. Experiments (configs/mlflow.yaml):
  yolo, vit          training settings, per-epoch curves, test metrics, calibration, latency, model size
  calibration        temperature scaling per model (before / after)
  hybrid             architectures C and D of Phase 2, plus the agreement analysis
  adaptive           architecture E and its routing operating points
  robustness         one run per degradation, metrics per severity (step = severity)
  explainability     Phase 6 summary metrics
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from cardetector.config import load_mlflow_config
from cardetector.tracking import clean_metrics, imported_run, setup

# Settings
ROOT = Path(__file__).resolve().parents[1]
FORCE = False
R = ROOT / "results"
PRED = ROOT / "outputs" / "predictions"
WEIGHTS = {"YOLO11s": ROOT / "outputs/train/yolo11s_cars/weights/best.pt",
           "ViT-B/16 384": ROOT / "outputs/vit/vit_b16_384_improved/best.pt",
           "ViT-B/16 224": ROOT / "outputs/vit/vit_b16_cars/best.pt"}


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def log_history(rows: list[dict], step_key: str = "epoch") -> None:
    import mlflow
    for r in rows:
        m = {k.replace("(", "").replace(")", "").replace("/", "_"): num(v) for k, v in r.items() if k != step_key}
        mlflow.log_metrics({k: v for k, v in m.items() if v is not None}, step=int(float(r[step_key])))


def confusion_csv(model_dir: str, key: str, names: list[str]) -> str | None:
    f = PRED / model_dir / "test.npz"
    if not f.exists():
        return None
    d = np.load(f)
    pred = d[key].argmax(1)
    if "n_boxes" in d.files:
        pred = np.where(d["n_boxes"] > 0, pred, -1)
    C = len(names)
    M = np.zeros((C, C + 1), int)                       # last column: no prediction
    np.add.at(M, (d["labels"], np.where(pred < 0, C, pred)), 1)
    lines = ["true \\ predicted," + ",".join(f'"{n}"' for n in names) + ",no prediction"]
    lines += [f'"{names[i]}",' + ",".join(map(str, M[i])) for i in range(C)]
    return "\n".join(lines) + "\n"


def model_run(cfg, key: str, model: str, run_name: str, params: dict, history: Path | None, extra_files: list[Path],
              npz: tuple[str, str] | None, names: list[str], latency_keys: list[str], test_info: dict) -> None:
    import mlflow
    p1, lat = json.loads((R / "phase1/metrics.json").read_text()), json.loads((R / "phase1/latency.json").read_text())
    files = [R / "phase1/metrics.json", R / "phase1/per_class.csv"] + ([history] if history else []) + extra_files
    if latency_keys:
        files.append(R / "phase1/latency.json")
    with imported_run(cfg, key, run_name, f"{key}/{run_name}", [rel(f) for f in files], FORCE) as run:
        if run is None:
            print(f"  skip (already imported): {key}/{run_name}")
            return
        mlflow.set_tag("model", model)
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        if history:
            log_history(read_csv(history))
        m = p1["models"][model]
        mlflow.log_metrics(clean_metrics({"test": m["full"], "test_clean": m["clean"],
                                          "temperature_val": m["temperature_from_val"]}))
        # per-class precision / recall / F1 (macro means as metrics, the table as an artifact)
        rows = read_csv(R / "phase1/per_class.csv")
        for stat in ("precision", "recall", "f1"):
            mlflow.log_metric(f"test.macro_{stat}", float(np.mean([float(r[f"{model} {stat}"]) for r in rows])))
        table = "class,support,precision,recall,f1\n" + "".join(
            f'"{r["class"]}",{r["support"]},{r[f"{model} precision"]},{r[f"{model} recall"]},{r[f"{model} f1"]}\n' for r in rows)
        mlflow.log_text(table, "per_class.csv")
        if npz and (cm := confusion_csv(*npz, names)):
            mlflow.log_text(cm, "confusion_matrix.csv")
        for k in latency_keys:
            L = lat["results"][k]
            prec = k.split()[-1]
            mlflow.log_metrics(clean_metrics({f"latency.{prec}": {s: L[s]["median"] for s in ("decode", "pre", "fwd", "post", "e2e")},
                                              f"latency.{prec}.e2e_p95": L["e2e"]["p95"],
                                              f"gpu_memory_mb.{prec}.batch1": L["peak_memory_mb_batch1"],
                                              f"throughput.{prec}": {f"batch{b}": t["images_per_s"] for b, t in L["throughput"].items()}}))
        w = WEIGHTS.get(model)
        if w and w.exists():
            mlflow.log_metric("model_size_mb", w.stat().st_size / 2 ** 20)
        mlflow.log_metrics(clean_metrics(test_info))
        for f in extra_files:
            if f.suffix in (".png", ".jpg"):
                mlflow.log_artifact(str(f), "figures")
        print(f"  imported: {key}/{run_name}")


def main() -> None:
    import mlflow
    cfg = load_mlflow_config()
    setup(cfg)
    cats = sorted(json.loads((ROOT / "data/stanford_cars/annotations/test.json").read_text(encoding="utf-8"))["categories"],
                  key=lambda c: c["id"]) if (ROOT / "data/stanford_cars/annotations/test.json").exists() else []
    names = [c["name"] for c in cats]
    D = R / "data"

    # 1. YOLO
    info = json.loads((D / "yolo/yolo11s_cars_run_info.json").read_text())
    box = json.loads((D / "yolo/yolo11s_cars_test_results.json").read_text())["summary"]
    model_run(cfg, "yolo", "YOLO11s", "yolo11s_cars", {"base_model": info["model"], **info["train_args"]},
              D / "yolo/yolo11s_cars_train_history.csv",
              [D / "yolo/yolo11s_cars_run_info.json", D / "yolo/yolo11s_cars_test_results.json",
               R / "phase1/confusion_brand.png", R / "figures/training_curves.png"],
              ("yolo11s_cars", "scores"), names, ["YOLO11s fp32", "YOLO11s fp16"],
              {"box": {k: box[k] for k in ("AP", "AP50", "AP75")}, "params_M": 9.5})

    # 2. ViT (two runs)
    for run, model, lat in (("vit_b16_cars", "ViT-B/16 224", []),
                            ("vit_b16_384_improved", "ViT-B/16 384", ["ViT-B/16 384 fp32", "ViT-B/16 384 fp16", "ViT-B/16 384 bf16"])):
        tm = json.loads((D / f"vit/{run}_test_metrics.json").read_text())
        model_run(cfg, "vit", model, run, {"base_model": tm["model"], **tm["settings"]}, D / f"vit/{run}_history.csv",
                  [D / f"vit/{run}_test_metrics.json"], (run, "logits"), names, lat,
                  {"params_M": tm["params_M"], "train_hours": tm["train_hours"]})

    # 3. calibration
    p1 = json.loads((R / "phase1/metrics.json").read_text())
    for model, m in p1["models"].items():
        with imported_run(cfg, "calibration", f"temperature scaling - {model}", f"calibration/{model}",
                          [rel(R / "phase1/metrics.json")], FORCE) as run:
            if run is None:
                print(f"  skip (already imported): calibration/{model}")
                continue
            mlflow.set_tag("model", model)
            mlflow.log_params({"method": "temperature scaling", "fitted_on": "validation", "ece_bins": 15})
            mlflow.log_metrics(clean_metrics({"temperature": m["temperature_from_val"], "before": m["full"]["uncalibrated_T1"],
                                              "after": m["full"]["temperature_scaled"]}))
            mlflow.log_artifact(str(R / "phase1/reliability.png"), "figures")
            print(f"  imported: calibration/{model}")

    # 4. hybrid (C, D) and 5. adaptive (E)
    p2 = json.loads((R / "phase2/metrics.json").read_text())
    for system, m in p2["systems"].items():
        key = "adaptive" if system.startswith("E") else "hybrid"
        with imported_run(cfg, key, system, f"{key}/{system}", [rel(R / "phase2/metrics.json")], FORCE) as run:
            if run is None:
                print(f"  skip (already imported): {key}/{system}")
                continue
            mlflow.set_tag("architecture", system.split()[0])
            params = {"temperatures_fitted_on": "validation"}
            if system in p2["fusion_params_val"]:
                params.update(p2["fusion_params_val"][system])
            if key == "adaptive":
                ad = p2["adaptive"]
                params.update({"signal": ad["chosen_signal_on_val"], "target_val_accuracy": ad["target_val_accuracy"],
                               "tau": ad["operating_points"][ad["chosen_signal_on_val"]]["tau"]})
                mlflow.log_metrics(clean_metrics({"operating_points": ad["operating_points"],
                                                  "signal_auroc": ad["signal_auroc_for_yolo_errors"]}))
                mlflow.log_artifact(str(R / "phase2/adaptive.png"), "figures")
            mlflow.log_params(params)
            mlflow.log_metrics(clean_metrics(m))
            print(f"  imported: {key}/{system}")
    with imported_run(cfg, "hybrid", "agreement YOLO vs ViT", "hybrid/agreement", [rel(R / "phase2/metrics.json")], FORCE) as run:
        if run is not None:
            mlflow.log_metrics(clean_metrics(p2["agreement"]))
            for f in ("accuracy_vs_latency.png", "roi_variants.png", "failures.png"):
                mlflow.log_artifact(str(R / "phase2" / f), "figures")
            print("  imported: hybrid/agreement")

    # 6. robustness: one run per degradation, step = severity
    rows = read_csv(R / "phase5/robustness.csv")
    for deg in dict.fromkeys(r["degradation"] for r in rows):
        rs = [r for r in rows if r["degradation"] == deg]
        with imported_run(cfg, "robustness", deg, f"robustness/{deg}", [rel(R / "phase5/robustness.csv")], FORCE) as run:
            if run is None:
                print(f"  skip (already imported): robustness/{deg}")
                continue
            mlflow.log_params({"family": rs[0]["family"], "levels": ", ".join(r["parameter"] for r in rs),
                               "images": 1950, "working_resolution": 640})
            fields = [k for k in rs[0] if k not in ("degradation", "family", "parameter", "severity", "A_ci", "B_ci", "D_ci", "E_ci")]
            for r in rs:
                mlflow.log_metrics({k: v for k in fields if (v := num(r[k])) is not None}, step=int(r["severity"]))
            for k in ("A_acc", "B_acc", "D_acc", "E_acc", "A_ece", "B_ece"):
                mlflow.log_metric(f"mean.{k}", float(np.mean([float(r[k]) for r in rs])))
            print(f"  imported: robustness/{deg}")
    with imported_run(cfg, "robustness", "summary figures", "robustness/summary", [rel(R / "phase5/metrics.md")], FORCE) as run:
        if run is not None:
            for f in ("heatmap.png", "severity_curves.png", "calibration.png", "physics.png"):
                mlflow.log_artifact(str(R / "phase5" / f), "figures")
            mlflow.log_artifact(str(R / "phase5/metrics.md"))

    # 7. explainability
    with imported_run(cfg, "explainability", "Phase 6 summary", "explainability/phase6", [rel(R / "phase6/metrics.json")], FORCE) as run:
        if run is not None:
            mlflow.log_metrics(clean_metrics(json.loads((R / "phase6/metrics.json").read_text())))
            for f in ("deletion.png", "stability.png", "pca.png"):
                mlflow.log_artifact(str(R / "phase6" / f), "figures")
            mlflow.log_artifact(str(R / "phase6/metrics.md"))
            print("  imported: explainability/phase6")
    print(f"done: {cfg.tracking_uri}")


if __name__ == "__main__":
    main()
