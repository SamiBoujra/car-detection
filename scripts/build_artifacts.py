"""Build the serving artifacts and check them against the published results (CPU, ~1 min).

HOW TO RUN: click "Run Python File" in VS Code. Needs the Phase 1 predictions (outputs/predictions/) and
results/phase2/metrics.json. Nothing is re-fitted: the parameters ARE the Phase 2 values fitted on the
validation split; this script copies them into a versioned file and records where they come from.

Check (the build fails if it does not hold): replaying every strategy through serving.strategies.decide on
the stored test predictions must reproduce the Phase 1 / Phase 2 top-1 to 0.01 point, i.e. the production
decision code is the code that produced the reported numbers.

Outputs: artifacts/class_map.json, artifacts/calibration.json
MLflow (if LOG_TO_MLFLOW): one run in car-recognition/calibration, tagged source=executed, with the parameters,
the replayed top-1 per strategy, the ViT share of the adaptive strategy, and both files as artifacts.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from cardetector.reproducibility import git_commit, sha256
from cardetector.serving import STRATEGIES, Calibration, ClassMap, decide

# Settings
ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data" / "stanford_cars" / "annotations" / "test.json"
PHASE1 = ROOT / "results" / "phase1" / "metrics.json"
PHASE2 = ROOT / "results" / "phase2" / "metrics.json"
PRED = ROOT / "outputs" / "predictions"
YOLO_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
VIT_WEIGHTS = ROOT / "outputs" / "vit" / "vit_b16_384_improved" / "best.pt"
OUT = ROOT / "artifacts"
TOLERANCE = 1e-4                       # 0.01 point
LOG_TO_MLFLOW = True                   # record the build in MLflow (configs/mlflow.yaml)


def published_top1() -> dict[str, float]:
    p1 = json.loads(PHASE1.read_text())["models"]
    sysd = json.loads(PHASE2.read_text())["systems"]
    return {"yolo": p1["YOLO11s"]["full"]["top1"], "vit": p1["ViT-B/16 384"]["full"]["top1"],
            "fusion": sysd["D log-linear A+B"]["full"]["top1"], "adaptive": sysd["E adaptive (small margin)"]["full"]["top1"]}


def main() -> None:
    p2 = json.loads(PHASE2.read_text())
    fp = p2["fusion_params_val"]["D log-linear A+B"]
    assert p2["adaptive"]["chosen_signal_on_val"] == "small margin"
    cal = Calibration(
        t_yolo=p2["temperatures_val"]["A"], t_vit=p2["temperatures_val"]["B"],
        fusion_w=fp["w_yolo"], fusion_t=fp["T_D"],
        adaptive_tau=p2["adaptive"]["operating_points"]["small margin"]["tau"],
        provenance={"fitted_on": "validation split (1,215 images), Phase 2",
                    "source_file": str(PHASE2.relative_to(ROOT)).replace("\\", "/"),
                    "source_commit": git_commit(PHASE2),
                    "yolo_weights_sha256": sha256(YOLO_WEIGHTS), "vit_weights_sha256": sha256(VIT_WEIGHTS),
                    "built": date.today().isoformat()})

    # replay on the stored test predictions
    y = np.load(PRED / "yolo11s_cars" / "test.npz")
    v = np.load(PRED / "vit_b16_384_improved" / "test.npz")
    assert (y["files"] == v["files"]).all()
    labels, ref = y["labels"], published_top1()
    got, vit_share = {}, None
    for s in STRATEGIES:
        P, route = decide(s, cal, scores=y["scores"].astype(np.float64), valid=y["n_boxes"] > 0,
                          vit_logits=v["logits"].astype(np.float64))
        ok = P.argmax(1) == labels
        if s in ("yolo", "adaptive"):          # no box and not routed: no prediction (Phase 1 protocol)
            ok &= (y["n_boxes"] > 0) | (route if route is not None else False)
        got[s] = float(ok.mean())
        extra = f"   ViT called on {route.mean():.2%} of images" if route is not None else ""
        if route is not None:
            vit_share = float(route.mean())
        status = "OK" if abs(got[s] - ref[s]) < TOLERANCE else "MISMATCH"
        print(f"{s:9s} replay {100 * got[s]:.2f} %   published {100 * ref[s]:.2f} %   {status}{extra}")
        if status != "OK":
            raise SystemExit(f"{s}: replay {got[s]} != published {ref[s]}; artifacts not written")

    cal = Calibration(**{**cal.__dict__, "verified_test_top1": {k: round(v, 6) for k, v in got.items()}})
    if (OUT / "calibration.json").exists():   # unchanged content keeps its build date: rebuilding is byte-identical
        old = Calibration.load(OUT / "calibration.json")
        if {**old.provenance, "built": None} == {**cal.provenance, "built": None} and old.verified_test_top1 == cal.verified_test_top1                 and old.version == cal.version:
            cal = Calibration(**{**cal.__dict__, "provenance": {**cal.provenance, "built": old.provenance["built"]}})
    cal.save(OUT / "calibration.json")
    ClassMap.from_coco(ANNOTATIONS).save(OUT / "class_map.json")
    print(f"written: artifacts/calibration.json (version {cal.version}), artifacts/class_map.json")
    if LOG_TO_MLFLOW:
        log_build(cal, got, vit_share)


def log_build(cal: Calibration, got: dict[str, float], vit_share: float | None) -> None:
    import mlflow

    from cardetector.config import load_mlflow_config
    from cardetector.tracking import executed_run, setup
    cfg = load_mlflow_config()
    setup(cfg)
    with executed_run(cfg, "calibration", f"serving artifacts {cal.version}",
                      {"calibration_version": cal.version, "params_source_commit": cal.provenance["source_commit"]}):
        mlflow.log_params({"t_yolo": cal.t_yolo, "t_vit": cal.t_vit, "fusion_w": cal.fusion_w, "fusion_t": cal.fusion_t,
                           "adaptive_tau": cal.adaptive_tau, "adaptive_signal": cal.adaptive_signal,
                           "yolo_weights_sha256": cal.provenance["yolo_weights_sha256"],
                           "vit_weights_sha256": cal.provenance["vit_weights_sha256"]})
        mlflow.log_metrics({f"replay_test_top1.{k}": v for k, v in got.items()})
        if vit_share is not None:
            mlflow.log_metric("replay_adaptive_vit_share", vit_share)
        mlflow.log_artifact(str(OUT / "calibration.json"))
        mlflow.log_artifact(str(OUT / "class_map.json"))
    print(f"logged to MLflow: {cfg.tracking_uri}")


if __name__ == "__main__":
    main()
