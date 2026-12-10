"""Model registry commands: register, list, compare, promote, rollback, load-test.

HOW TO RUN: set ACTION (and its arguments) in the settings block and click "Run Python File", or from a terminal:
    python scripts/model_registry.py register            # new version from the current weights + artifacts/
    python scripts/model_registry.py list
    python scripts/model_registry.py promote 1           # policy-checked (configs/mlflow.yaml)
    python scripts/model_registry.py promote 2 --force --reason "..."
    python scripts/model_registry.py rollback --reason "..."
    python scripts/model_registry.py compare 1 2
    python scripts/model_registry.py load-test           # load models:/car-recognizer@champion and predict

Metrics attached to a registered version (what the promotion policy reads) are NOT re-measured here; they are
the verified values of the exact weights + calibration being registered, and each records its source:
  top1             replay of the stored test predictions through the serving code (artifacts/calibration.json)
  ece              results/phase2/metrics.json (fusion, adaptive) or results/phase1/metrics.json (yolo, vit)
  latency_ms       batch-1 median: Phase 1 measurement (yolo, vit) or Phase 2 estimate from stage timings
  robustness_top1  mean top-1 over the 95 degraded conditions of results/phase5/robustness.csv
A version registered after retraining must be evaluated first (its results files regenerated), otherwise the
check against the weight checksums below refuses to register it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# Settings (used when the script is run without arguments)
ACTION = "list"                 # register | list | compare | promote | rollback | load-test
VERSION = None                  # promote: version to promote; compare: first version
OTHER = None                    # compare: second version
FORCE = False                   # promote even if the policy fails (needs REASON)
REASON = ""
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [ROOT / "data/stanford_cars/images/test" / f for f in ("00001.jpg", "00087.jpg", "01234.jpg")]

STRATEGY_SOURCES = {   # strategy -> (Phase 1 model or Phase 2 system, Phase 5 column, Phase 1 latency key)
    "yolo": ("YOLO11s", "A_acc", "YOLO11s fp32"),
    "vit": ("ViT-B/16 384", "B_acc", "ViT-B/16 384 bf16"),
    "fusion": ("D log-linear A+B", "D_acc", None),
    "adaptive": ("E adaptive (small margin)", "E_acc", None),
}


def verified_metrics(strategy: str, serving) -> tuple[dict[str, float], dict[str, str]]:
    from cardetector.reproducibility import git_commit, sha256
    from cardetector.serving import Calibration
    cal = Calibration.load(serving.artifacts.calibration)
    want = {"yolo": cal.provenance.get("yolo_weights_sha256"), "vit": cal.provenance.get("vit_weights_sha256")}
    have = {"yolo": sha256(serving.models.yolo_weights), "vit": sha256(serving.models.vit_run / "best.pt")}
    if want != have:
        raise SystemExit("the weights differ from those the calibration and the results were computed for; "
                         "evaluate them and rebuild artifacts/ first (scripts/build_artifacts.py)")
    name, rob_col, lat_key = STRATEGY_SOURCES[strategy]
    p1, p2 = ROOT / "results/phase1/metrics.json", ROOT / "results/phase2/metrics.json"
    lat, rob = ROOT / "results/phase1/latency.json", ROOT / "results/phase5/robustness.csv"
    c = lambda p: f"{p.relative_to(ROOT).as_posix()}@{(git_commit(p) or 'uncommitted')[:8]}"
    m, src = {"top1": cal.verified_test_top1[strategy]}, {"top1": f"replay of stored test predictions, calibration {cal.version}"}
    if lat_key:
        full = json.loads(p1.read_text())["models"][name]["full"]
        m["ece"], src["ece"] = full["temperature_scaled"]["ece"], c(p1)
        m["latency_ms"] = json.loads(lat.read_text())["results"][lat_key]["e2e"]["median"]
        src["latency_ms"] = f"{c(lat)} (measured, batch 1, end-to-end median)"
    else:
        sysd = json.loads(p2.read_text())["systems"][name]
        m["ece"], src["ece"] = sysd["full"]["ece"], c(p2)
        m["latency_ms"] = sysd["latency_ms_estimate"]
        src["latency_ms"] = f"{c(p2)} (estimate from Phase 1 stage timings, not an end-to-end measurement)"
    with open(rob, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["degradation"] != "clean"]
    m["robustness_top1"] = float(np.mean([float(r[rob_col]) for r in rows]))
    src["robustness_top1"] = f"{c(rob)} (mean over {len(rows)} degraded conditions)"
    return m, src


def cmd_register(cfg) -> None:
    from cardetector.config import load_config
    from cardetector.registry import register
    from cardetector.tracking import executed_run, setup
    setup(cfg)
    serving = load_config()
    metrics, sources = verified_metrics(cfg.promotion_policy.strategy, serving)
    with executed_run(cfg, "registry", "register car-recognizer", {"policy_strategy": cfg.promotion_policy.strategy}) as run:
        v = register(cfg, serving, metrics, sources, description=f"hybrid YOLO11s + ViT-B/16 384, default strategy "
                     f"{serving.inference.strategy}; policy metrics for strategy {cfg.promotion_policy.strategy}")
    print(f"registered {cfg.registry.model_name} version {v} (alias {cfg.registry.challenger_alias}), run {run.info.run_id}")
    for k in metrics:
        print(f"  {k:16s} {metrics[k]:.4f}   {sources[k]}")


def cmd_list(cfg) -> None:
    from cardetector.registry import versions
    from cardetector.tracking import setup
    setup(cfg)
    vs = versions(cfg)
    if not vs:
        print(f"no versions of {cfg.registry.model_name} registered yet")
    for d in vs:
        ms = "  ".join(f"{k}={v:.4f}" for k, v in sorted(d["metrics"].items()))
        print(f"v{d['version']:<3} {','.join(d['aliases']) or '-':22s} {ms}  calibration={d['calibration_version']}  "
              f"created={d['created']}")


def cmd_promote(cfg, version: str, force: bool, reason: str) -> None:
    from cardetector.registry import PolicyViolation, promote
    from cardetector.tracking import setup
    setup(cfg)
    try:
        r = promote(cfg, version, force=force, reason=reason)
    except PolicyViolation as e:
        print(f"REFUSED: {e}")
        sys.exit(1)
    for line in r.passed:
        print(f"  pass  {line}")
    for line in r.failed:
        print(f"  FAIL  {line}  (forced: {reason})")
    print(f"version {version} is now {cfg.registry.champion_alias}")


def cmd_rollback(cfg, reason: str) -> None:
    from cardetector.registry import rollback
    from cardetector.tracking import setup
    setup(cfg)
    try:
        new, old = rollback(cfg, reason or "manual rollback")
    except RuntimeError as e:
        print(f"REFUSED: {e}")
        sys.exit(1)
    print(f"{cfg.registry.champion_alias}: version {old} -> version {new}  ({cfg.registry.previous_alias} is now {old})")


def cmd_compare(cfg, a: str, b: str) -> None:
    from cardetector.registry import compare
    from cardetector.tracking import setup
    setup(cfg)
    for k, d in compare(cfg, a, b).items():
        diff = f"{d['difference']:+.4f}" if d["difference"] is not None else "n/a"
        print(f"{k:16s} v{a}={d[a]}  v{b}={d[b]}  difference={diff}")


def cmd_load_test(cfg) -> None:
    """Load the champion exactly as a consumer would and check it against the in-process Predictor."""
    import mlflow
    import pandas as pd
    from PIL import Image

    from cardetector.config import load_config
    from cardetector.serving.predictor import Predictor
    from cardetector.tracking import setup
    setup(cfg)
    uri = f"models:/{cfg.registry.model_name}@{cfg.registry.champion_alias}"
    model = mlflow.pyfunc.load_model(uri)
    images = [p for p in EXAMPLES if p.exists()]
    df = pd.DataFrame({"image": [p.read_bytes() for p in images]})
    out = model.predict(df)
    ref = Predictor(load_config())
    same = 0
    for p, (_, row) in zip(images, out.iterrows()):
        r = ref.predict(np.asarray(Image.open(p).convert("RGB")))
        ok = r.label == row["label"] and abs(r.confidence - row["confidence"]) < 1e-6
        same += ok
        print(f"{p.name}: {row['label']} ({row['confidence']:.3f}), ViT {'called' if row['routed_to_vit'] else 'not called'}"
              f"   in-process Predictor: {'identical' if ok else f'DIFFERENT ({r.label}, {r.confidence:.3f})'}")
    print(f"{uri}: {same}/{len(images)} identical to the in-process Predictor")
    if same != len(images):
        sys.exit(1)


def main() -> None:
    from cardetector.config import load_mlflow_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default=ACTION,
                    choices=["register", "list", "compare", "promote", "rollback", "load-test"])
    ap.add_argument("version", nargs="?", default=VERSION)
    ap.add_argument("other", nargs="?", default=OTHER)
    ap.add_argument("--force", action="store_true", default=FORCE)
    ap.add_argument("--reason", default=REASON)
    a = ap.parse_args()
    cfg = load_mlflow_config()
    if a.action == "register":
        cmd_register(cfg)
    elif a.action == "list":
        cmd_list(cfg)
    elif a.action == "promote":
        if a.version is None:
            ap.error("promote needs a version")
        cmd_promote(cfg, str(a.version), a.force, a.reason)
    elif a.action == "rollback":
        cmd_rollback(cfg, a.reason)
    elif a.action == "compare":
        if a.version is None or a.other is None:
            ap.error("compare needs two versions")
        cmd_compare(cfg, str(a.version), str(a.other))
    else:
        cmd_load_test(cfg)


if __name__ == "__main__":
    main()
