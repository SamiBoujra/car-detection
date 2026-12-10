"""Promotion policy (pure) and registry operations on a temporary MLflow store with dummy models (CPU, no weights)."""

from __future__ import annotations

import pytest

mlflow = pytest.importorskip("mlflow")

from cardetector.config import PromotionPolicy, load_mlflow_config  # noqa: E402
from cardetector.registry import PolicyViolation, check_policy, compare, promote, register, rollback, versions  # noqa: E402
from cardetector.tracking import setup  # noqa: E402

POLICY = PromotionPolicy(strategy="adaptive", min_top1=0.935, max_ece=0.03, max_latency_ms=15.0,
                         min_robustness_top1=0.80, max_top1_drop_vs_champion=0.002)
BASELINE = {"top1": 0.940375, "ece": 0.01556, "latency_ms": 11.99, "robustness_top1": 0.8582}


# ---------------------------------------------------------------- policy

def test_baseline_passes():
    r = check_policy(BASELINE, None, POLICY)
    assert r.ok and not r.failed and len(r.passed) == 4


@pytest.mark.parametrize("key,value", [("top1", 0.93), ("ece", 0.05), ("latency_ms", 20.0), ("robustness_top1", 0.7)])
def test_each_rule_can_fail(key, value):
    r = check_policy({**BASELINE, key: value}, None, POLICY)
    assert not r.ok and [f.split(":")[0] for f in r.failed] == [key]


def test_missing_metric_fails():
    r = check_policy({k: v for k, v in BASELINE.items() if k != "ece"}, None, POLICY)
    assert not r.ok and r.failed == ["ece: not measured"]


def test_threshold_uses_raw_value_not_rounded():
    assert not check_policy({**BASELINE, "top1": 0.93496}, None, POLICY).ok     # displays as 0.9350
    assert check_policy({**BASELINE, "top1": 0.935}, None, POLICY).ok


def test_regression_vs_champion():
    champ = {**BASELINE, "top1": 0.95}
    assert check_policy({**BASELINE, "top1": 0.9481}, champ, POLICY).ok          # drop 0.0019 <= 0.002
    r = check_policy({**BASELINE, "top1": 0.947}, champ, POLICY)                 # drop 0.003
    assert not r.ok and r.failed[0].startswith("top1_vs_champion")


# ---------------------------------------------------------------- registry operations

class _Dummy(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input, params=None):
        return model_input


@pytest.fixture
def store(tmp_path):
    before = mlflow.get_tracking_uri()
    cfg = load_mlflow_config(overrides={"tracking_uri": f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
                                        "artifact_root": str(tmp_path / "art")}, env={})
    setup(cfg)
    yield cfg
    mlflow.set_tracking_uri(before)


def _add_version(cfg, metrics: dict) -> str:
    with mlflow.start_run():
        info = mlflow.pyfunc.log_model(name="model", python_model=_Dummy(), registered_model_name=cfg.registry.model_name)
    v = str(info.registered_model_version)
    for k, x in metrics.items():
        mlflow.MlflowClient().set_model_version_tag(cfg.registry.model_name, v, f"metric.{k}", str(x))
    return v


def _aliases(cfg) -> dict[str, str]:
    return {a: str(v) for a, v in mlflow.MlflowClient().get_registered_model(cfg.registry.model_name).aliases.items()}


def test_promote_rollback_cycle(store):
    v1 = _add_version(store, BASELINE)
    promote(store, v1)
    assert _aliases(store) == {"champion": v1}

    v2 = _add_version(store, {**BASELINE, "top1": 0.9410})
    promote(store, v2)
    assert _aliases(store) == {"champion": v2, "previous": v1}

    assert rollback(store, "test") == (v1, v2)
    assert _aliases(store) == {"champion": v1, "previous": v2}
    tags = mlflow.MlflowClient().get_model_version(store.registry.model_name, v2).tags
    assert tags["rollback_reason"] == "test"

    vs = versions(store)
    assert [d["version"] for d in vs] == [v2, v1] and vs[1]["aliases"] == ["champion"]
    assert compare(store, v1, v2)["top1"]["difference"] == pytest.approx(0.9410 - BASELINE["top1"])


def test_policy_blocks_and_force_needs_reason(store):
    v1 = _add_version(store, BASELINE)
    promote(store, v1)
    bad = _add_version(store, {**BASELINE, "top1": 0.936})              # passes min_top1, regresses vs champion
    with pytest.raises(PolicyViolation) as e:
        promote(store, bad)
    assert any(r.startswith("top1_vs_champion") for r in e.value.reasons)
    assert _aliases(store)["champion"] == v1                            # nothing changed
    with pytest.raises(ValueError):
        promote(store, bad, force=True)
    promote(store, bad, force=True, reason="accepted for test")
    tags = mlflow.MlflowClient().get_model_version(store.registry.model_name, bad).tags
    assert tags["promotion_forced"] == "True" and "top1_vs_champion" in tags["policy_failed"]


def test_rollback_without_previous_refused(store):
    promote(store, _add_version(store, BASELINE))
    with pytest.raises(RuntimeError):
        rollback(store, "nothing to go back to")


def test_register_requires_policy_metrics(store):
    with pytest.raises(ValueError, match="ece"):
        register(store, serving=None, metrics={"top1": 0.94, "latency_ms": 12, "robustness_top1": 0.85},
                 metric_sources={})
