"""Phase 5: accuracy, calibration and uncertainty of A (YOLO), B (ViT), D (fusion), E (adaptive) under degradation.

HOW TO RUN: click "Run Python File" in VS Code, after run_robustness.py. CPU, ~2 min.
Temperatures, fusion weight and the adaptive threshold are the Phase 2 values, fitted on CLEAN validation
images (results/phase2/metrics.json); nothing is re-fitted on degraded images.

Outputs (results/phase5/): metrics.md, robustness.csv, heatmap.png, severity_curves.png, physics.png,
calibration.png, gallery.png, failures.png
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cardetector.degradations import DEGRADATIONS, apply, physical_quality, to_working_resolution
from cardetector.evaluation import logit, probabilistic_metrics, softmax, wilson, with_abstentions
from cardetector.fusion import auroc, loglinear_logits

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section evaluate_robustness)
params = load_params("evaluate_robustness")
ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "outputs" / "phase5"
PHASE2 = ROOT / "results" / "phase2" / "metrics.json"
OUT = ROOT / "results" / "phase5"
GALLERY_IMAGE = None     # index in the robustness subset for gallery.png; None = the highest-resolution image
SEED = params["seed"]
COL = {"A": "#257de0", "B": "#00b894", "D": "#8a5cd1", "E": "#e07b00"}
LABEL = {"A": "A  YOLO11s", "B": "B  ViT-B/16", "D": "D  fusion", "E": "E  adaptive"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": "#191919",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def systems(d: dict, p2: dict) -> dict:
    """Calibrated probabilities of A, B, D, E for one condition, plus validity and E's ViT calls."""
    T = p2["temperatures_val"]
    fp = p2["fusion_params_val"]["D log-linear A+B"]
    tau = p2["adaptive"]["operating_points"]["small margin"]["tau"]
    valid = d["n_boxes"] > 0
    PA = with_abstentions(softmax(logit(d["yolo_scores"].astype(np.float64)), T["A"]), valid)
    PB = softmax(d["vit_logits"].astype(np.float64), T["B"])
    PD = softmax(loglinear_logits(PA, PB, fp["w_yolo"]), fp["T_D"])
    srt = np.sort(PA, 1)
    call = -(srt[:, -1] - srt[:, -2]) >= tau
    PE = np.where(call[:, None], PD, PA)
    return {"A": (PA, valid), "B": (PB, None), "D": (PD, None), "E": (PE, valid | call), "call": call}


def condition_metrics(P, valid, y) -> dict:
    correct = P.argmax(1) == y
    if valid is not None:
        correct &= valid
    pm = probabilistic_metrics(P, y)
    conf = P.max(1)
    return {"acc": float(correct.mean()), "ci": wilson(int(correct.sum()), len(y)), "ece": pm["ece"],
            "nll": pm["nll"], "mean_conf": float(conf.mean()), "auroc_conf_errors": auroc(-conf, ~correct),
            "correct": correct}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p2 = json.loads(PHASE2.read_text())
    rows, per_image = [], {}
    clean = np.load(IN / "clean_0.npz")
    y = clean["labels"]
    conds = [("clean", "clean", 0, 0)] + [(n, fam, s, lv) for n, (fam, _, lvls) in DEGRADATIONS.items()
                                          for s, lv in enumerate(lvls, start=1)]
    for name, fam, sev, lv in conds:
        f = IN / f"{name}_{sev}.npz"
        if not f.exists():
            print(f"missing {f.name}: run run_robustness.py first")
            return
        d = np.load(f)
        assert (d["labels"] == y).all()
        S = systems(d, p2)
        row = {"degradation": name, "family": fam, "severity": sev, "parameter": lv, **physical_quality(name, lv),
               "vit_share_E": float(S["call"].mean())}
        for k in ("A", "B", "D", "E"):
            m = condition_metrics(*S[k], y)
            per_image[(name, sev, k)] = (m.pop("correct"), S[k][0].argmax(1))
            for a, b in m.items():
                row[f"{k}_{a}"] = b
        rows.append(row)

    with open(OUT / "robustness.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("degradation", "family", "severity", "parameter"), k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v[0]:.4f}-{v[1]:.4f}" if isinstance(v, tuple) else v) for k, v in r.items()})
    write_md(rows, len(y))
    plot_heatmap(rows)
    plot_curves(rows)
    plot_physics(rows)
    plot_calibration(rows)
    plot_gallery()
    plot_failures(per_image, y)
    print((OUT / "metrics.md").read_text(encoding="utf-8"))


def by(rows, name):
    return sorted([r for r in rows if r["degradation"] == name], key=lambda r: r["severity"])


def write_md(rows, n) -> None:
    c = rows[0]
    L = ["# Phase 5 results\n", f"{n} test images (10 per class, clean subset), 640 px working resolution. "
         "Accuracy in %. Clean accuracy: " + ", ".join(f"{LABEL[k]} {100 * c[k + '_acc']:.2f}" for k in "ABDE") + ".\n",
         "Mean accuracy over the 5 severities (relative to clean in brackets); ECE and the ViT share of E are means over severities.\n",
         "| degradation | family | A YOLO | B ViT | D fusion | E adaptive | E: share to ViT | ECE A | ECE B | AUROC conf. A | AUROC conf. B |",
         "|---|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for name, (fam, _, _) in DEGRADATIONS.items():
        rs = by(rows, name)
        cell = lambda k: f"{100 * np.mean([r[k + '_acc'] for r in rs]):.1f} ({np.mean([r[k + '_acc'] for r in rs]) / c[k + '_acc']:.2f})"
        mean = lambda key: np.mean([r[key] for r in rs])
        L.append(f"| {name} | {fam} | {cell('A')} | {cell('B')} | {cell('D')} | {cell('E')} | {100 * mean('vit_share_E'):.0f} % | "
                 f"{100 * mean('A_ece'):.1f} | {100 * mean('B_ece'):.1f} | {mean('A_auroc_conf_errors'):.2f} | {mean('B_auroc_conf_errors'):.2f} |")
    L.append(f"\nClean: E sends {100 * c['vit_share_E']:.0f} % of images to the ViT; ECE A {100 * c['A_ece']:.1f}, B {100 * c['B_ece']:.1f}; "
             f"AUROC A {c['A_auroc_conf_errors']:.2f}, B {c['B_auroc_conf_errors']:.2f}.")
    L += ["\n## Accuracy per severity (%)\n", "| degradation | parameter | " + " | ".join(f"sev {s}" for s in range(1, 6)) + " |",
          "|---|---|" + "---|" * 5]
    for name, (_, plab, _) in DEGRADATIONS.items():
        rs = by(rows, name)
        L.append(f"| {name} | {plab} | " + " | ".join(
            f"{r['parameter']}: A {100 * r['A_acc']:.0f} / B {100 * r['B_acc']:.0f} / D {100 * r['D_acc']:.0f}" for r in rs) + " |")
    (OUT / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_heatmap(rows) -> None:
    names = list(DEGRADATIONS)
    c = rows[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 7.5), sharey=True)
    mats = {k: np.array([[100 * (c[k + "_acc"] - r[k + "_acc"]) for r in by(rows, n)] for n in names]) for k in "ABD"}
    vmax = max(m.max() for m in mats.values())
    for ax, k in zip(axes, "ABD"):
        im = ax.imshow(mats[k], cmap="Reds", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(names)):
            for j in range(5):
                v = mats[k][i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > vmax * 0.55 else "#333333")
        ax.set_xticks(range(5), [f"{s}" for s in range(1, 6)])
        ax.set_xlabel("severity")
        ax.grid(False)
        ax.set_title(f"{LABEL[k]}: accuracy loss (points)")
    axes[0].set_yticks(range(len(names)), [f"{n} ({DEGRADATIONS[n][0]})" for n in names])
    fig.colorbar(im, ax=axes, shrink=0.5, label="points lost vs clean")
    fig.savefig(OUT / "heatmap.png", dpi=150)
    plt.close(fig)


def plot_curves(rows) -> None:
    names = list(DEGRADATIONS)
    fig, axes = plt.subplots(4, 5, figsize=(16, 13))
    c = rows[0]
    for ax, n in zip(axes.flat, names):
        rs = by(rows, n)
        xs = [0] + [r["severity"] for r in rs]
        for k in "ABDE":
            ax.plot(xs, [100 * c[k + "_acc"]] + [100 * r[k + "_acc"] for r in rs], marker="o", ms=3, lw=1.6, color=COL[k],
                    ls="--" if k == "E" else "-", label=LABEL[k])
        ax.set_title(n)
        ax.set_xticks(xs, ["clean"] + [str(r["parameter"]) for r in rs], fontsize=7)
        ax.set_xlabel(DEGRADATIONS[n][1], fontsize=7)
    axes.flat[-1].axis("off")
    axes.flat[0].set_ylabel("top-1 (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "severity_curves.png", dpi=130)
    plt.close(fig)


def plot_physics(rows) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    markers = {"defocus": "o", "gaussian_psf": "s", "motion_blur": "^", "resolution": "D",
               "shot_noise": "o", "read_noise": "s", "low_light": "^"}
    c = rows[0]
    for ax, key, names, xl in ((axes[0], "mtf50", ["defocus", "gaussian_psf", "motion_blur", "resolution"], "MTF50 (cycles / pixel, 640 px image)"),
                               (axes[1], "snr_db", ["shot_noise", "read_noise", "low_light"], "SNR at mid grey (dB)")):
        for n in names:
            rs = by(rows, n)
            for k in "AB":
                ax.plot([r[key] for r in rs], [100 * r[k + "_acc"] for r in rs], marker=markers[n], color=COL[k],
                        ls="-", lw=1, ms=6, mfc="white" if k == "A" else COL[k], label=f"{LABEL[k]}, {n}")
        for k in "AB":
            ax.axhline(100 * c[k + "_acc"], color=COL[k], lw=0.8, ls=":")
        ax.set_xlabel(xl)
        ax.set_ylabel("top-1 (%)")
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_title("Accuracy vs MTF50: four PSF shapes")
    axes[0].invert_xaxis()
    axes[1].set_title("Accuracy vs SNR: three noise models")
    axes[1].invert_xaxis()
    ax = axes[2]
    for n, ls in (("resolution", "-"), ("nearest_resampling", "--")):
        rs = by(rows, n)
        for k in "AB":
            ax.plot([1] + [r["parameter"] for r in rs], [100 * c[k + "_acc"]] + [100 * r[k + "_acc"] for r in rs], ls, marker="o",
                    ms=4, color=COL[k], label=f"{LABEL[k]}, {'area (anti-aliased)' if n == 'resolution' else 'nearest (aliased)'}")
    ax.set_xlabel("sampling factor f (pixels 640 / f on the long side)")
    ax.set_ylabel("top-1 (%)")
    ax.set_title("Same sampling, with and without aliasing")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "physics.png", dpi=150)
    plt.close(fig)


def plot_calibration(rows) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for k in "AB":
        ax.scatter([100 * r[k + "_mean_conf"] for r in rows], [100 * r[k + "_acc"] for r in rows], s=14, color=COL[k],
                   alpha=0.7, label=LABEL[k])
    lo = min(min(r["A_acc"], r["B_acc"], r["A_mean_conf"], r["B_mean_conf"]) for r in rows) * 100 - 3
    ax.plot([lo, 100], [lo, 100], color="#bbbbbb", ls="--", lw=1, label="confidence = accuracy")
    ax.set_xlabel("mean confidence (%)")
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_title("Each dot = one degraded condition: below the line = over-confident")
    ax.legend(fontsize=8)
    ax = axes[1]
    c = rows[0]
    for k in "AB":
        ax.scatter([100 * (c[k + "_acc"] - r[k + "_acc"]) for r in rows], [r[k + "_auroc_conf_errors"] for r in rows],
                   s=14, color=COL[k], alpha=0.7, label=LABEL[k])
    ax.set_xlabel("accuracy loss vs clean (points)")
    ax.set_ylabel("AUROC of confidence for detecting errors")
    ax.set_title("Does confidence still separate right from wrong answers?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)
    plt.close(fig)


def _subset():
    spec = importlib.util.spec_from_file_location("run_robustness", ROOT / "scripts" / "run_robustness.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_robustness"] = mod
    spec.loader.exec_module(mod)
    return mod.select_images()


def _degraded(i: int, name: str, sev: int, files, boxes) -> np.ndarray:
    """Re-creates exactly the image of run_robustness.py (same seeds)."""
    from PIL import Image
    load = lambda j: to_working_resolution(np.asarray(Image.open(ROOT / "data/stanford_cars/images/test" / files[j]).convert("RGB")))
    img, s = load(i)
    if name == "clean":
        return img
    cid = list(DEGRADATIONS).index(name) + 1
    other = load((i + len(files) // 2) % len(files))[0] if name == "background" else None
    return apply(name, DEGRADATIONS[name][2][sev - 1], img, np.random.default_rng([SEED, cid * 10 + sev, i]),
                 box=boxes[i] * s, other=other)


def plot_gallery() -> None:
    from PIL import Image
    files, _, boxes = _subset()
    gi = GALLERY_IMAGE
    if gi is None:
        gi = int(np.argmax([min(Image.open(ROOT / "data/stanford_cars/images/test" / f).size) for f in files]))
    names = ["clean"] + list(DEGRADATIONS)
    fig, axes = plt.subplots(4, 5, figsize=(17, 10.5))
    for ax, n in zip(axes.flat, names):
        ax.imshow(_degraded(gi, n, 3, files, boxes))
        ax.set_axis_off()
        ax.set_title(n if n == "clean" else f"{n}: {DEGRADATIONS[n][2][2]}", fontsize=8, fontweight="normal")
    fig.suptitle("Every degradation at severity 3 (of 5), same test image", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "gallery.png", dpi=130)
    plt.close(fig)


def plot_failures(per_image, y) -> None:
    """Images that the fusion D gets right when clean and wrong at severity 3."""
    files, _, boxes = _subset()
    import json as _j
    names = [c["name"] for c in sorted(_j.loads((ROOT / "data/stanford_cars/annotations/test.json").read_text(encoding="utf-8"))["categories"],
                                       key=lambda c: c["id"])]
    ok_clean = per_image[("clean", 0, "D")][0]
    rng = np.random.default_rng(SEED)
    show = ["defocus", "motion_blur", "low_light", "jpeg", "occlusion", "scale", "haze", "chromatic_aberration"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, n in zip(axes.flat, show):
        corr, pred = per_image[(n, 3, "D")]
        cand = np.nonzero(ok_clean & ~corr)[0]
        ax.set_axis_off()
        if len(cand) == 0:
            ax.set_title(f"{n}: no new error at severity 3", fontsize=8)
            continue
        i = int(rng.choice(cand))
        ax.imshow(_degraded(i, n, 3, files, boxes))
        ax.set_title(f"{n} (sev. 3)\ntrue: {names[y[i]]}\npred: {names[pred[i]]}", fontsize=8, fontweight="normal", loc="left")
    fig.suptitle("Fusion D: right on the clean image, wrong after degradation (random examples)", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "failures.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
