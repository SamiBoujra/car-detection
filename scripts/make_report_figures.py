"""Summary figures for the README, computed from the Phase 1 predictions and the Phase 2 fitted parameters.

HOW TO RUN: click "Run Python File" in VS Code, after evaluate_models.py and evaluate_hybrids.py. CPU, ~10 s.
The top-1 of every system is recomputed here and checked against results/phase1 and results/phase2.

Outputs (results/figures/): model_comparison.png, agreement.png, risk_coverage.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cardetector.evaluation import logit, softmax, wilson, with_abstentions
from cardetector.fusion import loglinear_logits

# Settings
ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "predictions"
P1 = ROOT / "results" / "phase1" / "metrics.json"
P2 = ROOT / "results" / "phase2" / "metrics.json"
OUT = ROOT / "results" / "figures"
DPI = 150
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"A": "#257de0", "B": "#00b894", "B224": "#9c9c9c", "D": "#6a4ce2", "E": "#f47230"}
LABEL = {"A": "YOLO11s", "B224": "ViT-B/16 224 px", "B": "ViT-B/16 384 px", "D": "fusion (YOLO × ViT)",
         "E": "adaptive (ViT on 10 %)"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def systems() -> tuple[dict, np.ndarray]:
    """Calibrated test probabilities of every system, as in evaluate_hybrids.py."""
    p2 = json.loads(P2.read_text())
    T = p2["temperatures_val"]
    fp = p2["fusion_params_val"]["D log-linear A+B"]
    tau = p2["adaptive"]["operating_points"]["small margin"]["tau"]
    y = np.load(PRED / "yolo11s_cars" / "test.npz")
    v = np.load(PRED / "vit_b16_384_improved" / "test.npz")
    v224 = np.load(PRED / "vit_b16_cars" / "test.npz")
    assert (y["files"] == v["files"]).all() and (y["files"] == v224["files"]).all()
    valid = y["n_boxes"] > 0
    PA = with_abstentions(softmax(logit(y["scores"].astype(np.float64)), T["A"]), valid)
    PB = softmax(v["logits"].astype(np.float64), T["B"])
    t224 = json.loads(P1.read_text())["models"]["ViT-B/16 224"]["temperature_from_val"]
    PB224 = softmax(v224["logits"].astype(np.float64), t224)
    PD = softmax(loglinear_logits(PA, PB, fp["w_yolo"]), fp["T_D"])
    srt = np.sort(PA, 1)
    call = -(srt[:, -1] - srt[:, -2]) >= tau
    PE = np.where(call[:, None], PD, PA)
    S = {"A": (PA, valid), "B224": (PB224, None), "B": (PB, None), "D": (PD, None), "E": (PE, valid | call)}
    return S, y["labels"]


def correct(P, valid, y) -> np.ndarray:
    c = P.argmax(1) == y
    return c & valid if valid is not None else c


def check(S, y) -> dict:
    """Recomputed top-1 must equal the reported values (to 0.01 point)."""
    p1, p2 = json.loads(P1.read_text())["models"], json.loads(P2.read_text())
    rep = {"A": p1["YOLO11s"]["full"]["top1"], "B": p1["ViT-B/16 384"]["full"]["top1"],
           "B224": p1["ViT-B/16 224"]["full"]["top1"]}
    acc = {k: float(correct(P, val, y).mean()) for k, (P, val) in S.items()}
    for k, r in rep.items():
        assert abs(acc[k] - r) < 1e-4, (k, acc[k], r)
    md = (ROOT / "results" / "phase2" / "metrics.md").read_text(encoding="utf-8")
    for k, row in (("D", "| D log-linear A+B |"), ("E", "| E adaptive (small margin) |")):
        r = float(next(l for l in md.splitlines() if l.startswith(row)).split("|")[2]) / 100
        assert abs(acc[k] - r) < 1e-4, (k, acc[k], r)
    return acc


def model_comparison(S, y, acc) -> None:
    p1 = json.loads(P1.read_text())["models"]
    order = ["B224", "B", "A", "E", "D"]
    ece = {"A": p1["YOLO11s"]["full"], "B": p1["ViT-B/16 384"]["full"], "B224": p1["ViT-B/16 224"]["full"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), width_ratios=[1.6, 1])
    ax = axes[0]
    n = len(y)
    for i, k in enumerate(order):
        c = int(correct(*S[k], y).sum())
        lo, hi = wilson(c, n)
        ax.errorbar(100 * acc[k], i, xerr=[[100 * (acc[k] - lo)], [100 * (hi - acc[k])]], fmt="o", ms=7,
                    color=COL[k], capsize=3, lw=1.5)
        ax.text(100 * hi + 0.15, i, f"{100 * acc[k]:.2f}", va="center", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(len(order)), [LABEL[k] for k in order])
    ax.set_xlim(85, 95.5)
    ax.set_xlabel("top-1 accuracy (%), 8,000 test images, 95 % Wilson interval")
    ax.set_title("Accuracy")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    for i, k in enumerate(["B224", "B", "A"]):
        m = ece[k]
        ax.plot([100 * m["uncalibrated_T1"]["ece"], 100 * m["temperature_scaled"]["ece"]], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter(100 * m["uncalibrated_T1"]["ece"], i, s=40, facecolor="white", edgecolor=COL[k], lw=1.5, zorder=2)
        ax.scatter(100 * m["temperature_scaled"]["ece"], i, s=40, color=COL[k], zorder=3)
    ax.set_yticks(range(3), [LABEL[k] for k in ["B224", "B", "A"]])
    ax.set_xlabel("expected calibration error (%), 15 bins")
    ax.set_title("Calibration: raw (○) → temperature-scaled (●)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=DPI); plt.close(fig)


def agreement(S, y) -> None:
    a, b = correct(*S["A"], y), correct(*S["B"], y)
    pa, pb = S["A"][0].argmax(1), S["B"][0].argmax(1)
    parts = [("both correct", int((a & b).sum()), "#d9d9d9"), ("only YOLO correct", int((a & ~b).sum()), COL["A"]),
             ("only ViT correct", int((~a & b).sum()), COL["B"]),
             ("both wrong, same class", int((~a & ~b & (pa == pb)).sum()), "#4d4d4d"),
             ("both wrong, different classes", int((~a & ~b & (pa != pb)).sum()), "#8c8c8c")]
    n = len(y)
    fig, ax = plt.subplots(figsize=(10, 2.3))
    for i, (lab, v, c) in enumerate(parts[1:][::-1]):
        ax.barh(i, v, color=c, height=0.62)
        ax.text(v + 5, i, f"{v}  ({100 * v / n:.2f} %)", va="center", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(4), [p[0] for p in parts[1:]][::-1])
    ax.set_xlabel("test images")
    ax.set_xlim(0, max(p[1] for p in parts[1:]) * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Where the models differ ({parts[0][1]:,} of {n:,} images are correct for both)")
    fig.savefig(OUT / "agreement.png", dpi=DPI); plt.close(fig)


def risk_coverage(S, y) -> dict:
    """Selective prediction: keep the images with the highest calibrated confidence; error rate of those kept.
    AURC = mean selective risk over all coverages (lower is better)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    aurc = {}
    for k in ["B", "A", "D"]:
        P, val = S[k]
        ok = correct(P, val, y)
        conf = np.where(val, P.max(1), 0.0) if val is not None else P.max(1)
        o = np.argsort(-conf, kind="stable")
        risk = 1 - np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
        cov = np.arange(1, len(o) + 1) / len(o)
        aurc[k] = float(risk.mean())
        ax.plot(100 * cov, 100 * risk, color=COL[k], lw=2, label=f"{LABEL[k]}  (AURC {100 * aurc[k]:.2f} %)")
    ax.set_xlabel("coverage: share of test images answered (%)")
    ax.set_ylabel("error rate on answered images (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Risk–coverage: rejecting the least confident images")
    fig.savefig(OUT / "risk_coverage.png", dpi=DPI); plt.close(fig)
    return aurc


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    S, y = systems()
    acc = check(S, y)
    model_comparison(S, y, acc)
    agreement(S, y)
    aurc = risk_coverage(S, y)
    for k in S:
        print(f"{LABEL[k]:28s} top-1 {100 * acc[k]:.2f} %" + (f"   AURC {100 * aurc[k]:.2f} %" if k in aurc else ""))
    for k in ["A", "B", "D"]:
        P, val = S[k]
        ok = correct(P, val, y)
        conf = np.where(val, P.max(1), 0.0) if val is not None else P.max(1)
        o = np.argsort(-conf, kind="stable")
        for c in (0.8, 0.9):
            m = int(c * len(o))
            print(f"  {LABEL[k]:26s} error at {c:.0%} coverage: {100 * (1 - ok[o[:m]].mean()):.2f} %")
    print(f"done: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
