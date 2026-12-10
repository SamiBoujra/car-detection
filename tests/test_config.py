"""Configuration loading, validation and environment overrides (no files besides the YAML)."""

import pytest
from pydantic import ValidationError

from cardetector.config import ROOT, load_config


def test_default_config_is_valid():
    cfg = load_config(env={})
    assert cfg.inference.strategy == "adaptive" and cfg.inference.top_k == 5
    assert cfg.models.yolo_weights.is_absolute() and str(cfg.models.yolo_weights).startswith(str(ROOT))


def test_env_and_argument_overrides():
    cfg = load_config(env={"CARDET__INFERENCE__STRATEGY": "fusion", "CARDET__INFERENCE__TOP_K": "3",
                           "CARDET__DEVICE": "cpu"})
    assert (cfg.inference.strategy, cfg.inference.top_k, cfg.device) == ("fusion", 3, "cpu")
    cfg = load_config(env={"CARDET__DEVICE": "cpu"}, overrides={"device": "auto"})
    assert cfg.device == "auto"                                   # argument beats environment


@pytest.mark.parametrize("bad", [{"inference": {"strategy": "fuse"}}, {"inference": {"top_k": 0}},
                                 {"device": "tpu"}, {"models": {"yolo_imgsz": 650}}, {"unknown_key": 1}])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValidationError):
        load_config(env={}, overrides=bad)


def test_missing_files_reported_not_raised(tmp_path):
    cfg = load_config(env={}, overrides={"models": {"yolo_weights": str(tmp_path / "none.pt")}})
    assert any("none.pt" in f for f in cfg.missing_files())
