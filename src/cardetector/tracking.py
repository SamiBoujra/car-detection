"""MLflow helpers: tracking set-up, provenance tags, dataset version, idempotent imports.

Every run carries the same provenance tags:
  source            "executed" (computed by this run) or "imported" (copied from a results file written
                    earlier); imported runs also carry source_files and source_commit (last git commit of
                    those files), so a number in MLflow can always be traced back to the file it came from.
  git_commit        HEAD of the code that logged the run, plus git_dirty (uncommitted changes present).
  dataset_version   short hash of the annotation and split files (the class order and the exact split).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from .config import ROOT, MlflowConfig
from .reproducibility import git_commit

DATASET_FILES = ["data/stanford_cars/annotations/train.json", "data/stanford_cars/annotations/test.json",
                 "data/stanford_cars/yolo/splits.json"]


def setup(cfg: MlflowConfig):
    """Point MLflow at the configured store; returns an MlflowClient."""
    import mlflow
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_registry_uri(cfg.tracking_uri)
    return mlflow.MlflowClient()


def experiment_id(cfg: MlflowConfig, key: str) -> str:
    """Get or create the experiment cfg.experiments[key], with its artifacts under cfg.artifact_root."""
    import mlflow
    name = cfg.experiments[key]
    exp = mlflow.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    location = (cfg.artifact_root / name.replace("/", "_")).as_uri()
    return mlflow.create_experiment(name, artifact_location=location)


def dataset_version(root: Path = ROOT) -> str:
    """12-character hash of the annotation and split files; 'unavailable' when they are absent (CI)."""
    h = hashlib.sha256()
    for f in DATASET_FILES:
        p = root / f
        if not p.exists():
            return "unavailable"
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def dvc_dataset_version(root: Path = ROOT) -> str:
    """DVC hash of the raw dataset (dataset.dvc); 'unavailable' without DVC tracking."""
    import yaml
    try:
        return yaml.safe_load((root / "dataset.dvc").read_text(encoding="utf-8"))["outs"][0]["md5"].removesuffix(".dir")
    except (OSError, KeyError, IndexError, TypeError):
        return "unavailable"


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                             text=True, check=True, cwd=ROOT).stdout
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return False


def base_tags(source: str, source_files: list[str] | None = None) -> dict[str, str]:
    assert source in ("executed", "imported")
    tags = {"source": source, "git_commit": git_commit() or "unknown", "git_dirty": str(git_dirty()).lower(),
            "dataset_version": dataset_version(), "dvc_dataset": dvc_dataset_version(), "logged_at": datetime.now().isoformat(timespec="seconds")}
    if source_files:
        tags["source_files"] = ", ".join(source_files)
        commits = {git_commit(ROOT / f) for f in source_files}
        tags["source_commit"] = ", ".join(sorted(c for c in commits if c)) or "uncommitted"
    return tags


def metric_name(name: str) -> str:
    """Make a string a valid MLflow metric name (alphanumerics, _ - . / and space only)."""
    for a, b in ((">=", "ge"), ("<=", "le"), (">", "gt"), ("<", "lt"), ("%", "pct"), ("+", "plus"), ("=", "eq")):
        name = name.replace(a, b)
    name = name.replace(" ", "_").replace("/", "_")
    return re.sub(r"[^0-9A-Za-z_.\-]", "", name)


def clean_metrics(d: dict, prefix: str = "") -> dict[str, float]:
    """Flatten nested dicts into MLflow metric names; keep finite numbers only."""
    out = {}
    for k, v in d.items():
        name = metric_name(f"{prefix}{k}")
        if isinstance(v, dict):
            out.update(clean_metrics(v, name + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[name] = float(v)
    return out


def find_run(cfg: MlflowConfig, key: str, import_key: str):
    """The existing run of experiment `key` tagged with this import_key, or None."""
    import mlflow
    runs = mlflow.search_runs([experiment_id(cfg, key)], filter_string=f"tags.import_key = '{import_key}'",
                              output_format="list")
    return runs[0] if runs else None


@contextmanager
def imported_run(cfg: MlflowConfig, key: str, name: str, import_key: str, source_files: list[str],
                 force: bool = False) -> Iterator[object | None]:
    """Start a run for imported historical results, unless one with this import_key already exists
    (yields None then), so that the import script can be run any number of times."""
    import mlflow
    old = find_run(cfg, key, import_key)
    if old is not None and not force:
        yield None
        return
    if old is not None:
        mlflow.MlflowClient().delete_run(old.info.run_id)
    with mlflow.start_run(experiment_id=experiment_id(cfg, key), run_name=name) as run:
        mlflow.set_tags({**base_tags("imported", source_files), "import_key": import_key})
        yield run


@contextmanager
def executed_run(cfg: MlflowConfig, key: str, name: str, extra_tags: dict | None = None):
    import mlflow
    with mlflow.start_run(experiment_id=experiment_id(cfg, key), run_name=name) as run:
        mlflow.set_tags({**base_tags("executed"), **(extra_tags or {})})
        yield run


def log_json(obj, artifact_file: str) -> None:
    import mlflow
    mlflow.log_text(json.dumps(obj, indent=1, default=str), artifact_file)
