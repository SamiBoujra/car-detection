"""Experiment parameters from params.yaml (the file DVC tracks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .config import ROOT

PARAMS_FILE = ROOT / "params.yaml"


def load_params(stage: str, path: str | Path | None = None) -> dict[str, Any]:
    """The section `stage` of params.yaml; a missing section is an error, not an empty default."""
    data = yaml.safe_load(Path(path or PARAMS_FILE).read_text(encoding="utf-8")) or {}
    if stage not in data:
        raise KeyError(f"no section '{stage}' in {path or PARAMS_FILE}")
    return data[stage]
