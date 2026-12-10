"""Decision rules and artifacts on small synthetic inputs with known answers (no models, no data)."""

import numpy as np
import pytest

from cardetector.serving import Calibration, ClassMap, decide, needs_vit, yolo_probs

CAL = Calibration(t_yolo=1.0, t_vit=1.0, fusion_w=0.5, fusion_t=1.0, adaptive_tau=-0.5)


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def test_yolo_probs_is_softmax_of_logits_and_uniform_without_box():
    s = sig([[2.0, 0.0, -1.0], [5.0, 0.0, 0.0]])
    P = yolo_probs(s, np.array([True, False]), CAL)
    e = np.exp([2.0, 0.0, -1.0])
    assert np.allclose(P[0], e / e.sum()) and np.allclose(P[1], 1 / 3)


def test_fusion_is_normalised_geometric_mean_at_w_half():
    s, z = sig([[1.0, 0.0, 0.0]]), np.array([[0.0, 2.0, 0.0]])
    P, route = decide("fusion", CAL, scores=s, valid=np.array([True]), vit_logits=z)
    pa, pb = np.exp([1.0, 0, 0]) / np.exp([1.0, 0, 0]).sum(), np.exp([0, 2.0, 0]) / np.exp([0, 2.0, 0]).sum()
    g = np.sqrt(pa * pb)
    assert route is None and np.allclose(P[0], g / g.sum())


def test_adaptive_routes_only_small_margins_and_accepts_partial_vit_rows():
    s = sig([[6.0, 0.0, 0.0], [0.1, 0.0, 0.0]])          # confident, then nearly tied
    valid = np.array([True, True])
    route = needs_vit(yolo_probs(s, valid, CAL), CAL)
    assert route.tolist() == [False, True]
    z = np.array([[0.0, 0.0, 9.0], [0.0, 0.0, 9.0]])
    full, _ = decide("adaptive", CAL, scores=s, valid=valid, vit_logits=z)
    part, _ = decide("adaptive", CAL, scores=s, valid=valid, vit_logits=z[route])
    assert np.allclose(full, part)
    assert full[0].argmax() == 0 and full[1].argmax() == 2       # the ViT decided the uncertain image only


def test_unknown_strategy_and_invalid_calibration():
    with pytest.raises(ValueError):
        decide("ensemble", CAL)
    with pytest.raises(ValueError):
        Calibration(t_yolo=0, t_vit=1, fusion_w=0.5, fusion_t=1, adaptive_tau=0)
    with pytest.raises(ValueError):
        Calibration(t_yolo=1, t_vit=1, fusion_w=1.5, fusion_t=1, adaptive_tau=0)


def test_artifacts_round_trip(tmp_path):
    CAL.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == CAL and len(CAL.version) == 8
    cm = ClassMap([{"index": 0, "name": "a"}, {"index": 1, "name": "b"}])
    cm.save(tmp_path / "m.json")
    assert ClassMap.load(tmp_path / "m.json").names == ["a", "b"]


def test_committed_artifacts_are_consistent():
    from cardetector.config import ROOT
    cal = Calibration.load(ROOT / "artifacts" / "calibration.json")
    cm = ClassMap.load(ROOT / "artifacts" / "class_map.json")
    assert len(cm) == 195 and cal.adaptive_signal == "small margin"
    assert cal.verified_test_top1["fusion"] > cal.verified_test_top1["yolo"]
