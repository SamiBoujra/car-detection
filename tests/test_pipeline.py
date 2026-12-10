"""Consistency of dvc.yaml, params.yaml and the scripts (CPU, no data needed)."""

from __future__ import annotations

import re

import pytest
import yaml

from cardetector.config import ROOT
from cardetector.params import load_params

DVC = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
GPU_STAGES = {"train_yolo", "train_vit", "export_predictions", "benchmark_latency", "roi_classification",
              "run_robustness", "run_explain"}


def _script(stage: dict) -> str:
    return re.match(r"python (scripts/\S+\.py)", stage["cmd"]).group(1)


@pytest.mark.parametrize("name", list(DVC))
def test_stage_script_exists_and_is_a_dependency(name):
    s = DVC[name]
    assert (ROOT / _script(s)).exists()
    assert _script(s) in s["deps"], "a stage must re-run when its script changes"


@pytest.mark.parametrize("name", list(DVC))
def test_stage_params_exist(name):
    for p in DVC[name].get("params", []):
        assert p in PARAMS, f"{name}: params section {p} missing from params.yaml"


@pytest.mark.parametrize("name", list(DVC))
def test_script_reads_the_params_it_declares(name):
    code = (ROOT / _script(DVC[name])).read_text(encoding="utf-8")
    for p in DVC[name].get("params", []):
        assert f'load_params("{p}")' in code


def test_gpu_stages_are_frozen():
    """dvc repro must never retrain or re-run GPU inference by accident."""
    for name in GPU_STAGES:
        assert DVC[name].get("frozen") is True, name
    assert {n for n, s in DVC.items() if s.get("frozen")} == GPU_STAGES


def test_results_in_git_are_not_cached():
    """results/ and artifacts/ are committed to Git; DVC must only record their hash."""
    for name, s in DVC.items():
        for kind in ("outs", "metrics"):
            for o in s.get(kind, []):
                path, opts = (o, {}) if isinstance(o, str) else next(iter(o.items()))
                if path.startswith(("results/", "artifacts/")):
                    assert opts.get("cache") is False, f"{name}: {path}"


def test_load_params_missing_section():
    with pytest.raises(KeyError):
        load_params("no_such_stage")
