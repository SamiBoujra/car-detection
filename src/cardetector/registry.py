"""MLflow model registry for the hybrid recogniser.

The deployable unit is the whole system, not one network: YOLO weights + ViT run (weights and settings) +
calibration (temperatures, fusion weight, routing threshold) + class map, wrapped as an MLflow pyfunc model
around serving.Predictor, so models:/car-recognizer@champion gives exactly the production decision code.

Aliases (configs/mlflow.yaml): champion = what production loads, challenger = newest registered candidate,
previous = the champion before the last promotion (target of a rollback). Promotion is explicit and checked
against the promotion policy; check_policy is a pure function so that it can be unit-tested without MLflow.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import mlflow
import pandas as pd

from .config import ROOT, MlflowConfig, PromotionPolicy, ServingConfig

POLICY_METRICS = ("top1", "ece", "latency_ms", "robustness_top1")   # what every registered version must carry
REQUIREMENTS = ("torch", "torchvision", "ultralytics", "transformers", "numpy", "pandas", "pillow", "pydantic",
                "mlflow")


class PolicyViolation(RuntimeError):
    def __init__(self, version: str, reasons: list[str]) -> None:
        super().__init__(f"version {version} does not satisfy the promotion policy: " + "; ".join(reasons))
        self.reasons = reasons


# ---------------------------------------------------------------- policy (pure)

@dataclass
class PolicyResult:
    ok: bool
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def check_policy(candidate: dict[str, float], champion: dict[str, float] | None, policy: PromotionPolicy) -> PolicyResult:
    """Every rule must pass. A metric that was not measured fails its rule (never passes silently)."""
    r = PolicyResult(ok=True)

    def rule(name: str, value: float | None, ok_fn, text: str) -> None:
        if value is None:
            r.failed.append(f"{name}: not measured")
        elif ok_fn(value):
            r.passed.append(f"{name}: {text}")
        else:
            r.failed.append(f"{name}: {text}")

    g = candidate.get                                    # raw values are compared ...

    def f(k: str) -> str:                                # ... rounded values are only displayed
        return "n/a" if g(k) is None else f"{float(g(k)):.4f}"

    rule("top1", g("top1"), lambda v: v >= policy.min_top1, f"{f('top1')} >= {policy.min_top1}")
    rule("ece", g("ece"), lambda v: v <= policy.max_ece, f"{f('ece')} <= {policy.max_ece}")
    rule("latency_ms", g("latency_ms"), lambda v: v <= policy.max_latency_ms, f"{f('latency_ms')} <= {policy.max_latency_ms}")
    rule("robustness_top1", g("robustness_top1"), lambda v: v >= policy.min_robustness_top1,
         f"{f('robustness_top1')} >= {policy.min_robustness_top1}")
    if champion is not None and champion.get("top1") is not None:
        floor = champion["top1"] - policy.max_top1_drop_vs_champion
        rule("top1_vs_champion", g("top1"), lambda v: v >= floor,
             f"{f('top1')} >= champion {champion['top1']:.4f} - {policy.max_top1_drop_vs_champion}")
    r.ok = not r.failed
    return r


# ---------------------------------------------------------------- pyfunc model

class CarRecognizerModel(mlflow.pyfunc.PythonModel):
    """Input: DataFrame with column `image` (encoded JPEG/PNG bytes) and optional `strategy`.
    Output: one row per image (label, index, confidence, strategy, routed_to_vit, top_k as JSON, ...)."""

    def load_context(self, context) -> None:
        from .serving.predictor import Predictor
        settings = json.loads(Path(context.artifacts["serving_settings"]).read_text())
        settings["models"].update(yolo_weights=context.artifacts["yolo_weights"], vit_run=context.artifacts["vit_run"])
        settings["artifacts"] = {"class_map": context.artifacts["class_map"],
                                 "calibration": context.artifacts["calibration"]}
        settings["device"] = os.environ.get("CARDET__DEVICE", settings.get("device", "auto"))
        self.predictor = Predictor(ServingConfig.model_validate(settings))

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        import io

        import numpy as np
        from PIL import Image
        rows = []
        for _, row in model_input.iterrows():
            rgb = np.asarray(Image.open(io.BytesIO(row["image"])).convert("RGB"))
            strategy = row.get("strategy") if isinstance(row.get("strategy"), str) and row.get("strategy") else None
            d = self.predictor.predict(rgb, strategy=strategy).to_dict()
            rows.append({"label": d["label"], "index": d["index"], "confidence": d["confidence"],
                         "strategy": d["strategy"], "routed_to_vit": d["routed_to_vit"],
                         "top_k": json.dumps(d["top_k"]), "box": json.dumps(d["box"]),
                         "timings_ms": json.dumps(d["timings_ms"])})
        return pd.DataFrame(rows)


def _signature():
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema
    inp = Schema([ColSpec("binary", "image"), ColSpec("string", "strategy", required=False)])
    out = Schema([ColSpec("string", "label", required=False), ColSpec("long", "index"), ColSpec("double", "confidence"),
                  ColSpec("string", "strategy"), ColSpec("boolean", "routed_to_vit"), ColSpec("string", "top_k"),
                  ColSpec("string", "box"), ColSpec("string", "timings_ms")])
    return ModelSignature(inputs=inp, outputs=out)


def pip_requirements() -> list[str]:
    """Pinned to the versions of this environment (local version labels such as +cu130 removed)."""
    out = []
    for pkg in REQUIREMENTS:
        try:
            out.append(f"{pkg}=={metadata.version(pkg).split('+')[0]}")
        except metadata.PackageNotFoundError:
            pass
    return out


def _stage(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)                                   # same volume: no copy
    except OSError:
        shutil.copy2(src, dst)


# ---------------------------------------------------------------- registry operations

def client() -> mlflow.MlflowClient:
    return mlflow.MlflowClient()


def register(cfg: MlflowConfig, serving: ServingConfig, metrics: dict[str, float], metric_sources: dict[str, str],
             run_id: str | None = None, description: str = "") -> str:
    """Log the hybrid system as a pyfunc model in the active run and register it as a new version
    (alias challenger). Returns the version number. Call inside mlflow.start_run()."""
    from .serving.artifacts import Calibration
    missing = [m for m in POLICY_METRICS if m not in metrics]
    if missing:
        raise ValueError(f"a registered version must carry the policy metrics; missing: {missing}")
    cal = Calibration.load(serving.artifacts.calibration)
    settings = serving.model_dump(mode="json", by_alias=True, exclude={"artifacts"})
    for k in ("yolo_weights", "vit_run"):
        settings["models"].pop(k)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "vit_run").mkdir()
        for f in ("best.pt", "test_metrics.json"):
            _stage(serving.models.vit_run / f, tmp / "vit_run" / f)
        (tmp / "serving_settings.json").write_text(json.dumps(settings, indent=1))
        mlflow.log_metrics({f"candidate.{k}": float(v) for k, v in metrics.items()})
        mlflow.set_tags({f"metric_source.{k}": v for k, v in metric_sources.items()})
        mlflow.log_params({"calibration_version": cal.version, "strategy_default": serving.inference.strategy,
                           "yolo_weights_sha256": cal.provenance.get("yolo_weights_sha256"),
                           "vit_weights_sha256": cal.provenance.get("vit_weights_sha256")})
        info = mlflow.pyfunc.log_model(
            name="model", python_model=CarRecognizerModel(),
            artifacts={"yolo_weights": str(serving.models.yolo_weights), "vit_run": str(tmp / "vit_run"),
                       "class_map": str(serving.artifacts.class_map), "calibration": str(serving.artifacts.calibration),
                       "serving_settings": str(tmp / "serving_settings.json")},
            code_paths=[str(ROOT / "src" / "cardetector")], pip_requirements=pip_requirements(),
            signature=_signature(), registered_model_name=cfg.registry.model_name)
    version = str(info.registered_model_version)
    c = client()
    for k, v in metrics.items():
        c.set_model_version_tag(cfg.registry.model_name, version, f"metric.{k}", str(v))
    c.set_model_version_tag(cfg.registry.model_name, version, "calibration_version", cal.version)
    if description:
        c.update_model_version(cfg.registry.model_name, version, description=description)
    c.set_registered_model_alias(cfg.registry.model_name, cfg.registry.challenger_alias, version)
    return version


def version_metrics(cfg: MlflowConfig, version: str) -> dict[str, float]:
    mv = client().get_model_version(cfg.registry.model_name, version)
    return {k[len("metric."):]: float(v) for k, v in mv.tags.items() if k.startswith("metric.")}


def alias_version(cfg: MlflowConfig, alias: str) -> str | None:
    try:
        return str(client().get_model_version_by_alias(cfg.registry.model_name, alias).version)
    except mlflow.exceptions.MlflowException:
        return None


def promote(cfg: MlflowConfig, version: str, force: bool = False, reason: str = "") -> PolicyResult:
    """Make `version` the champion if it satisfies the policy (or force=True with a reason).
    The replaced champion gets the alias previous."""
    r = cfg.registry
    champion = alias_version(cfg, r.champion_alias)
    result = check_policy(version_metrics(cfg, version),
                          version_metrics(cfg, champion) if champion and champion != version else None,
                          cfg.promotion_policy)
    if not result.ok and not force:
        raise PolicyViolation(version, result.failed)
    if force and not reason:
        raise ValueError("a forced promotion needs a reason")
    c = client()
    if champion and champion != version:
        c.set_registered_model_alias(r.model_name, r.previous_alias, champion)
    c.set_registered_model_alias(r.model_name, r.champion_alias, version)
    if alias_version(cfg, r.challenger_alias) == version:
        c.delete_registered_model_alias(r.model_name, r.challenger_alias)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for k, v in {"promoted_at": now, "promotion_forced": str(force), "promotion_reason": reason or "policy passed",
                 "policy_failed": "; ".join(result.failed) or "none"}.items():
        c.set_model_version_tag(r.model_name, version, k, v)
    return result


def rollback(cfg: MlflowConfig, reason: str) -> tuple[str, str]:
    """Champion <- previous, previous <- the demoted champion (so a second rollback undoes the first).
    Returns (new champion, demoted version)."""
    r = cfg.registry
    champion, previous = alias_version(cfg, r.champion_alias), alias_version(cfg, r.previous_alias)
    if previous is None:
        raise RuntimeError("no previous version to roll back to")
    c = client()
    c.set_registered_model_alias(r.model_name, r.champion_alias, previous)
    if champion:
        c.set_registered_model_alias(r.model_name, r.previous_alias, champion)
        c.set_model_version_tag(r.model_name, champion, "rolled_back_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        c.set_model_version_tag(r.model_name, champion, "rollback_reason", reason)
    return previous, champion


def versions(cfg: MlflowConfig) -> list[dict]:
    """All versions with their aliases, policy metrics and key tags, newest first."""
    c = client()
    try:
        aliases = c.get_registered_model(cfg.registry.model_name).aliases
    except mlflow.exceptions.MlflowException:
        return []
    by_version: dict[str, list[str]] = {}
    for a, v in aliases.items():
        by_version.setdefault(str(v), []).append(a)
    out = []
    for mv in c.search_model_versions(f"name = '{cfg.registry.model_name}'"):
        out.append({"version": str(mv.version), "aliases": sorted(by_version.get(str(mv.version), [])),
                    "metrics": {k[7:]: float(v) for k, v in mv.tags.items() if k.startswith("metric.")},
                    "calibration_version": mv.tags.get("calibration_version"), "run_id": mv.run_id,
                    "created": datetime.fromtimestamp(mv.creation_timestamp / 1000, timezone.utc).isoformat(timespec="seconds"),
                    "promoted_at": mv.tags.get("promoted_at")})
    return sorted(out, key=lambda d: int(d["version"]), reverse=True)


def compare(cfg: MlflowConfig, a: str, b: str) -> dict[str, dict]:
    ma, mb = version_metrics(cfg, a), version_metrics(cfg, b)
    return {k: {a: ma.get(k), b: mb.get(k), "difference": (mb[k] - ma[k]) if k in ma and k in mb else None}
            for k in sorted(set(ma) | set(mb))}
