"""Classification metrics, calibration and statistical tests (numpy only).

Notation: N images, C classes, P (N, C) predicted probabilities, y (N,) true class indices,
pred = argmax_c P. An image can be marked invalid (e.g. YOLO found no box): it then has no
prediction, counts as wrong for every top-k metric, and gets the uniform distribution 1/C for the
probabilistic metrics (the model abstained, so it gets no credit and no extra penalty).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

EPS = 1e-12


# probabilities
def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / temperature
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def logit(s: np.ndarray) -> np.ndarray:
    """Inverse sigmoid, used to turn YOLO's per-class sigmoid scores into logits."""
    s = np.clip(np.asarray(s, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(s) - np.log1p(-s)


def with_abstentions(P: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    if valid is None:
        return P
    P = P.copy()
    P[~valid] = 1.0 / P.shape[1]
    return P


# accuracy-type metrics
def topk_hits(scores: np.ndarray, y: np.ndarray, k: int, valid: np.ndarray | None = None) -> np.ndarray:
    """(N,) bool: true class among the k highest scores of the same image.
    Ties are broken towards the lower class index, as argmax does, so that top-1 here equals the accuracy of
    predictions(). Ties are real: the ViT logits were exported in bf16 (~3 significant digits)."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    hit = (top == y[:, None]).any(1)
    return hit if valid is None else hit & valid


def predictions(scores: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """argmax class, -1 where the model gave no prediction."""
    pred = scores.argmax(1)
    if valid is not None:
        pred = np.where(valid, pred, -1)
    return pred


def confusion_matrix(pred: np.ndarray, y: np.ndarray, num_classes: int) -> np.ndarray:
    """(C, C + 1) counts, rows = true class, columns = predicted class; last column = no prediction."""
    cm = np.zeros((num_classes, num_classes + 1), dtype=np.int64)
    np.add.at(cm, (y, np.where(pred < 0, num_classes, pred)), 1)
    return cm


def per_class_scores(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall, F1 and support per class from a confusion matrix (zero division -> 0)."""
    C = cm.shape[0]
    tp = np.diag(cm[:, :C]).astype(float)
    support = cm.sum(1).astype(float)              # true images of the class
    predicted = cm[:, :C].sum(0).astype(float)     # images predicted as the class
    precision = np.divide(tp, predicted, out=np.zeros(C), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(C), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(C), where=precision + recall > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def macro_f1(pred: np.ndarray, y: np.ndarray, num_classes: int) -> float:
    """Macro F1 from predictions only (fast: per-class counts, no confusion matrix); used by the bootstrap.
    Same convention as per_class_scores: zero division -> 0, average over classes present in y."""
    C = num_classes
    tp = np.bincount(y[pred == y], minlength=C).astype(float)
    predicted = np.bincount(pred[pred >= 0], minlength=C).astype(float)
    support = np.bincount(y, minlength=C).astype(float)
    denom = predicted + support                       # F1 = 2 TP / (TP + FP + TP + FN)
    f1 = np.divide(2 * tp, denom, out=np.zeros(C), where=denom > 0)
    return float(f1[support > 0].mean())


def classification_metrics(scores: np.ndarray, y: np.ndarray, make_of_class: np.ndarray,
                           valid: np.ndarray | None = None) -> dict:
    C = scores.shape[1]
    pred = predictions(scores, valid)
    pc = per_class_scores(confusion_matrix(pred, y, C))
    present = pc["support"] > 0
    w = pc["support"][present] / pc["support"][present].sum()
    brand_hit = (pred >= 0) & (make_of_class[np.maximum(pred, 0)] == make_of_class[y])
    return {
        "top1": float(topk_hits(scores, y, 1, valid).mean()),
        "top3": float(topk_hits(scores, y, 3, valid).mean()),
        "top5": float(topk_hits(scores, y, 5, valid).mean()),
        "balanced_accuracy": float(pc["recall"][present].mean()),
        "macro_f1": float(pc["f1"][present].mean()),
        "weighted_f1": float((pc["f1"][present] * w).sum()),
        "brand_accuracy": float(brand_hit.mean()),
        "no_prediction": int((pred < 0).sum()),
    }


# proper scoring rules and calibration
def nll(P: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood -1/N sum_i log P[i, y_i] (natural log)."""
    return float(-np.log(np.clip(P[np.arange(len(y)), y], EPS, None)).mean())


def brier(P: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score 1/N sum_i sum_c (P[i, c] - 1[c = y_i])^2, in [0, 2]."""
    Q = P.copy()
    Q[np.arange(len(y)), y] -= 1.0
    return float((Q ** 2).sum(1).mean())


def reliability(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> dict:
    """Top-label reliability: equal-width confidence bins on [0, 1].
    ECE = sum_b (n_b / N) |acc_b - conf_b|,  MCE = max_b |acc_b - conf_b| over non-empty bins."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    acc = np.bincount(idx, weights=correct.astype(float), minlength=bins)
    conf = np.bincount(idx, weights=confidence, minlength=bins)
    nz = n > 0
    acc[nz] /= n[nz]
    conf[nz] /= n[nz]
    gap = np.abs(acc - conf)
    return {"ece": float((n[nz] / n.sum() * gap[nz]).sum()), "mce": float(gap[nz].max()),
            "edges": edges.tolist(), "count": n.tolist(), "accuracy": acc.tolist(), "confidence": conf.tolist()}


def probabilistic_metrics(P: np.ndarray, y: np.ndarray, bins: int = 15) -> dict:
    correct = P.argmax(1) == y
    rel = reliability(P.max(1), correct, bins)
    return {"nll": nll(P, y), "brier": brier(P, y), "ece": rel["ece"], "mce": rel["mce"],
            "mean_confidence": float(P.max(1).mean()), "reliability": rel}


def fit_temperature(z: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """T minimising NLL(softmax(z / T)) on held-out data. NLL is convex in 1/T, hence unimodal in
    log T on this interval: golden-section search on log T."""
    f = lambda t: nll(softmax(z, math.exp(t)), y)
    a, b = math.log(lo), math.log(hi)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return math.exp((a + b) / 2)


# uncertainty of the estimates
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k / n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap: stat(idx) is re-computed on n_boot resamples (with replacement) of the
    n image indices. Passing the same idx to two models gives a PAIRED interval."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Paired test of equal accuracy. b = only A correct, c = only B correct.
    Under H0 each discordant image is A-only with probability 1/2: b ~ Binomial(b + c, 1/2).
    Exact two-sided p = min(1, 2 P(X <= min(b, c))); chi2 with continuity correction for reference."""
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n if n else 0.0
    return {"only_a": b, "only_b": c, "p_exact": p, "chi2_cc": chi2}
