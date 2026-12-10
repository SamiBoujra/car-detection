"""Validated configuration for the production path (Predictor, CLI, API).

A YAML file is read, environment overrides are applied, and the result is validated by pydantic:
wrong types, unknown keys and invalid values (e.g. strategy "fuse") fail at start-up with a clear
message instead of deep inside a request.

The research scripts keep their settings blocks; this configuration only governs the serving path.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "serving.yaml"
DEFAULT_MLFLOW_CONFIG = ROOT / "configs" / "mlflow.yaml"
ENV_PREFIX = "CARDET__"

Strategy = Literal["yolo", "vit", "fusion", "adaptive"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoggingConfig(_Strict):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_format: bool = Field(True, alias="json")


class ModelsConfig(_Strict):
    yolo_weights: Path
    vit_run: Path
    yolo_imgsz: int = Field(640, ge=32, multiple_of=32)
    yolo_conf: float = Field(0.001, gt=0, lt=1)
    yolo_iou: float = Field(0.7, gt=0, lt=1)
    vit_bf16: bool = True
    verify_checksums: bool = True


class ArtifactsConfig(_Strict):
    class_map: Path
    calibration: Path


class InferenceConfig(_Strict):
    strategy: Strategy = "adaptive"
    top_k: int = Field(5, ge=1, le=195)
    warmup: bool = True


class ServingConfig(_Strict):
    seed: int = 0
    device: Literal["auto", "cuda", "cpu"] = "auto"
    logging: LoggingConfig = LoggingConfig()
    models: ModelsConfig
    artifacts: ArtifactsConfig
    inference: InferenceConfig = InferenceConfig()

    @model_validator(mode="after")
    def _absolute_paths(self) -> "ServingConfig":
        for section in (self.models, self.artifacts):
            for name, value in section:
                if isinstance(value, Path) and not value.is_absolute():
                    setattr(section, name, (ROOT / value).resolve())
        return self

    def missing_files(self) -> list[str]:
        """Files the Predictor needs that do not exist (checked at start-up, not at parse time,
        so that a configuration can be validated on a machine without the weights, e.g. in CI)."""
        need = [self.models.yolo_weights, self.models.vit_run / "best.pt", self.models.vit_run / "test_metrics.json",
                self.artifacts.class_map, self.artifacts.calibration]
        return [str(p) for p in need if not p.exists()]


def _env_overrides(env: dict[str, str]) -> dict[str, Any]:
    """CARDET__INFERENCE__TOP_K=3 -> {"inference": {"top_k": "3"}} (pydantic converts the type)."""
    out: dict[str, Any] = {}
    for key, value in env.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = key[len(ENV_PREFIX):].lower().split("__")
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = value
    return out


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None,
                env: dict[str, str] | None = None) -> ServingConfig:
    """Order of precedence: overrides argument > CARDET__ environment variables > YAML file."""
    path = Path(path or os.environ.get("CARDET_CONFIG", DEFAULT_CONFIG))
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data = _merge(data, _env_overrides(dict(os.environ) if env is None else env))
    data = _merge(data, overrides or {})
    return ServingConfig.model_validate(data)


# MLflow
class RegistryConfig(_Strict):
    model_name: str = "car-recognizer"
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"
    previous_alias: str = "previous"


class PromotionPolicy(_Strict):
    strategy: Strategy = "adaptive"
    min_top1: float = Field(ge=0, le=1)
    max_ece: float = Field(ge=0, le=1)
    max_latency_ms: float = Field(gt=0)
    min_robustness_top1: float = Field(ge=0, le=1)
    max_top1_drop_vs_champion: float = Field(ge=0, le=1)


class MlflowConfig(_Strict):
    tracking_uri: str
    artifact_root: Path
    experiments: dict[str, str]
    registry: RegistryConfig = RegistryConfig()
    promotion_policy: PromotionPolicy

    @model_validator(mode="after")
    def _resolve(self) -> "MlflowConfig":
        if not self.artifact_root.is_absolute():
            self.artifact_root = (ROOT / self.artifact_root).resolve()
        if self.tracking_uri.startswith("sqlite:///") and not Path(self.tracking_uri[10:]).is_absolute():
            self.tracking_uri = "sqlite:///" + (ROOT / self.tracking_uri[10:]).resolve().as_posix()
        return self


def load_mlflow_config(path: str | Path | None = None, overrides: dict | None = None,
                       env: dict[str, str] | None = None) -> MlflowConfig:
    """Same precedence as load_config; environment prefix CARDET_MLFLOW__ (e.g. CARDET_MLFLOW__TRACKING_URI)."""
    path = Path(path or os.environ.get("CARDET_MLFLOW_CONFIG", DEFAULT_MLFLOW_CONFIG))
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    env = dict(os.environ) if env is None else env
    data = _merge(data, _env_overrides({k.replace("CARDET_MLFLOW__", ENV_PREFIX, 1): v for k, v in env.items()
                                        if k.startswith("CARDET_MLFLOW__")}))
    data = _merge(data, overrides or {})
    return MlflowConfig.model_validate(data)
