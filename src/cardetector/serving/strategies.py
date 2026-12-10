"""The four decision rules, as pure NumPy functions on model outputs.

They are used by the online Predictor AND by the offline replay on the stored test predictions, so the
production path is checked against the published numbers with the very same code (docs/phase2_hybrid.md).

  yolo      P_A = softmax(logit(s) / T_A)                    s: 195 sigmoid scores of YOLO's top box
  vit       P_B = softmax(z / T_B)                           z: ViT logits
  fusion    P_D = softmax((w log P_A + (1 - w) log P_B) / T_D)
  adaptive  P_E = P_D if top1(P_A) - top2(P_A) <= -tau else P_A   (the ViT runs only in the first case)

An image where YOLO finds no box (all scores < conf) gets the uniform P_A: no information, as in Phase 1.
"""

from __future__ import annotations

import numpy as np

from ..evaluation import logit, softmax
from ..fusion import loglinear_logits
from .artifacts import Calibration

STRATEGIES = ("yolo", "vit", "fusion", "adaptive")


def yolo_probs(scores: np.ndarray, valid: np.ndarray, cal: Calibration) -> np.ndarray:
    P = softmax(logit(scores), cal.t_yolo)
    P[~np.asarray(valid, bool)] = 1.0 / P.shape[1]
    return P


def vit_probs(logits: np.ndarray, cal: Calibration) -> np.ndarray:
    return softmax(logits, cal.t_vit)


def fused_probs(PA: np.ndarray, PB: np.ndarray, cal: Calibration) -> np.ndarray:
    return softmax(loglinear_logits(PA, PB, cal.fusion_w), cal.fusion_t)


def needs_vit(PA: np.ndarray, cal: Calibration) -> np.ndarray:
    """Adaptive routing signal ('small margin', chosen on validation in Phase 2)."""
    s = np.sort(PA, 1)
    return -(s[:, -1] - s[:, -2]) >= cal.adaptive_tau


def decide(strategy: str, cal: Calibration, scores=None, valid=None, vit_logits=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Final probabilities (N, C) and, for 'adaptive', the boolean routing mask (N,).

    For 'adaptive', vit_logits may contain rows only for the routed images (online use) or for all images
    (offline replay); both give the same result."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    if strategy == "vit":
        return vit_probs(vit_logits, cal), None
    PA = yolo_probs(scores, valid, cal)
    if strategy == "yolo":
        return PA, None
    if strategy == "fusion":
        return fused_probs(PA, vit_probs(vit_logits, cal), cal), None
    route = needs_vit(PA, cal)
    P = PA.copy()
    if route.any():
        z = vit_logits if len(vit_logits) == int(route.sum()) and len(vit_logits) != len(PA) else vit_logits[route]
        P[route] = fused_probs(PA[route], vit_probs(z, cal), cal)
    return P, route
