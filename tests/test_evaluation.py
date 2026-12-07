"""Evaluation metrics on small inputs with answers computed by hand."""

import math

import numpy as np
import pytest

from cardetector.evaluation import (brier, classification_metrics, confusion_matrix, fit_temperature, mcnemar, nll,
                                    per_class_scores, reliability, softmax, topk_hits, wilson, with_abstentions)

# 4 images, 3 classes
SCORES = np.array([[0.7, 0.2, 0.1],    # true 0, pred 0
                   [0.1, 0.6, 0.3],    # true 1, pred 1
                   [0.5, 0.1, 0.4],    # true 2, pred 0 (2nd choice 2)
                   [0.2, 0.3, 0.5]])   # true 1, pred 2 (2nd choice 1)
Y = np.array([0, 1, 2, 1])
MAKE = np.array([0, 0, 1])             # classes 0 and 1 share a brand


def test_topk():
    assert topk_hits(SCORES, Y, 1).tolist() == [True, True, False, False]
    assert topk_hits(SCORES, Y, 2).tolist() == [True, True, True, True]
    valid = np.array([True, True, True, False])
    assert topk_hits(SCORES, Y, 2, valid).tolist() == [True, True, True, False]


def test_per_class_and_f1():
    cm = confusion_matrix(SCORES.argmax(1), Y, 3)
    pc = per_class_scores(cm)
    # class 0: tp 1, predicted 2, support 1 -> P 0.5 R 1 ; class 1: tp 1, pred 1, support 2 -> P 1 R 0.5
    # class 2: tp 0, predicted 1, support 1 -> P 0 R 0
    assert np.allclose(pc["precision"], [0.5, 1.0, 0.0])
    assert np.allclose(pc["recall"], [1.0, 0.5, 0.0])
    m = classification_metrics(SCORES, Y, MAKE)
    assert m["top1"] == 0.5
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert m["weighted_f1"] == pytest.approx((2 / 3 * 1 + 2 / 3 * 2 + 0) / 4)
    assert m["brand_accuracy"] == 0.5       # both errors cross brands (pred 0 / true 2, pred 2 / true 1)


def test_no_prediction_counts_as_wrong():
    valid = np.array([False, True, True, True])
    m = classification_metrics(SCORES, Y, MAKE, valid)
    assert m["top1"] == 0.25 and m["no_prediction"] == 1
    P = with_abstentions(SCORES, valid)
    assert np.allclose(P[0], 1 / 3)


def test_nll_brier():
    P = np.array([[0.8, 0.2], [0.4, 0.6]])
    y = np.array([0, 0])
    assert nll(P, y) == pytest.approx(-(math.log(0.8) + math.log(0.4)) / 2)
    assert brier(P, y) == pytest.approx(((0.2 ** 2 + 0.2 ** 2) + (0.6 ** 2 + 0.6 ** 2)) / 2)


def test_ece():
    conf = np.array([0.95, 0.95, 0.55, 0.55])
    correct = np.array([True, False, True, True])
    r = reliability(conf, correct, bins=10)
    # bin 0.9-1.0: acc 0.5 conf 0.95 ; bin 0.5-0.6: acc 1 conf 0.55 -> ECE = 0.5*0.45 + 0.5*0.45
    assert r["ece"] == pytest.approx(0.45)


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    z_true = rng.normal(size=(4000, 5)) * 2
    y = np.array([rng.choice(5, p=p) for p in softmax(z_true)])
    assert fit_temperature(3 * z_true, y) == pytest.approx(3, rel=0.1)   # over-confident by 3x -> T ~ 3


def test_wilson_and_mcnemar():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    a = np.array([True] * 10 + [False] * 2 + [True] * 5)
    b = np.array([False] * 10 + [True] * 2 + [True] * 5)
    t = mcnemar(a, b)
    assert (t["only_a"], t["only_b"]) == (10, 2)
    assert t["p_exact"] == pytest.approx(2 * sum(math.comb(12, i) for i in range(3)) / 2 ** 12)


def test_fast_macro_f1_matches_full_computation():
    rng = np.random.default_rng(1)
    S, y = rng.random((500, 12)), rng.integers(0, 12, 500)
    valid = rng.random(500) > 0.05
    from cardetector.evaluation import macro_f1, predictions
    full = classification_metrics(S, y, np.arange(12), valid)["macro_f1"]
    assert macro_f1(predictions(S, valid), y, 12) == pytest.approx(full)


def test_topk_ties_follow_argmax():
    from cardetector.evaluation import predictions, topk_hits
    s = np.array([[0.5, 0.5, 0.0], [0.1, 0.7, 0.7]])
    y = np.array([1, 2])
    assert not topk_hits(s, y, 1).any()                       # argmax picks the lower index: 0 and 1
    assert (topk_hits(s, y, 1) == (predictions(s) == y)).all()
    assert topk_hits(s, y, 2).all()

