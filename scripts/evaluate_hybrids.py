"""Phase 2: evaluate architectures A-E on the same test images (CPU, ~1 min).

HOW TO RUN: click "Run Python File" in VS Code, after run_roi_classification.py.
Method and formulas: docs/phase2_hybrid.md. Every temperature, weight and threshold is fitted on the
validation split; the test split is only scored.

Outputs: results/phase2/metrics.md, metrics.json, roi_variants.png, accuracy_vs_latency.png,
         adaptive.png, failures.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cardetector.cars_meta import parse_car_name
from cardetector.duplicates import duplicated_test_files
from cardetector.evaluation import (bootstrap_ci, classification_metrics, fit_temperature, logit, mcnemar, nll,
                                    probabilistic_metrics, softmax, with_abstentions)
from cardetector.fusion import (auroc, entropy, fit_linear, fit_loglinear, linear_pool, loglinear_logits, select)

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section evaluate_hybrids)
params = load_params("evaluate_hybrids")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
PRED = ROOT / "outputs" / "predictions"
ROI = ROOT / "outputs" / "phase2" / "roi"
LATENCY = ROOT / "results" / "phase1" / "latency.json"
OUT = ROOT / "results" / "phase2"
VARIANTS = ["tight", "m10", "m20", "letterbox_m10", "mask_m10"]
E_TOLERANCE = params["e_tolerance"]      # E: smallest ViT share whose val accuracy is within 0.25 pt of always fusing
N_BOOT = params["n_boot"]
SEED = params["seed"]
LIMIT = None      # e.g. 64 with outputs/phase2/roi_check (quick check of the code only)
TWINS = [{"Chevrolet Express Cargo Van 2007", "Chevrolet Express Van 2007", "GMC Savana Van 2012"},
         {"Dodge Sprinter Cargo Van 2009", "Mercedes-Benz Sprinter Van 2012"},
         {"Chevrolet Tahoe Hybrid SUV 2012", "GMC Yukon Hybrid SUV 2012"}]
C_YOLO, C_VIT, C_HYB, C_REF = "#257de0", "#00b894", "#8a5cd1", "#9c9c9c"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": "#191919",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return np.nan_to_num(inter / (area(a) + area(b) - inter), nan=0.0)


def load_split(split: str) -> dict:
    """Calibration-free raw outputs of every source for one split."""
    n = LIMIT
    y = {k: a[:n] for k, a in np.load(PRED / "yolo11s_cars" / f"{split}.npz").items() if k != "settings"}
    v = {k: a[:n] for k, a in np.load(PRED / "vit_b16_384_improved" / f"{split}.npz").items() if k != "settings"}
    assert (y["files"] == v["files"]).all()
    d = {"files": y["files"], "labels": y["labels"], "valid": y["n_boxes"] > 0, "n_boxes_025": y["n_boxes_025"],
         "z": {"A": logit(y["scores"]), "B": v["logits"]}}
    x, yy, w, h = y["gt_box"].T
    d["iou"] = iou_xyxy(np.nan_to_num(y["top_box"]), np.stack([x, yy, x + w, yy + h], 1))
    for box in ("yolo", "gt"):
        for var in VARIANTS:
            r = np.load(ROI / f"{box}_{var}" / f"{split}.npz")
            assert (r["files"] == y["files"]).all()
            d["z"][f"C {box} {var}"] = r["logits"]
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cats = sorted(json.loads((DATA / "annotations" / "test.json").read_text(encoding="utf-8"))["categories"],
                  key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    meta = [parse_car_name(n) for n in names]
    makes = sorted({m["make"] for m in meta})
    make_of = np.array([makes.index(m["make"]) for m in meta])
    val, test = load_split("val"), load_split("test")
    yv, yt = val["labels"], test["labels"]

    # calibrated probabilities (T on val) for every single-model source
    T, Pv, Pt = {}, {}, {}
    for k in val["z"]:
        m = val["valid"] if k == "A" else np.ones(len(yv), bool)
        T[k] = fit_temperature(val["z"][k][m], yv[m])
        Pv[k] = softmax(val["z"][k], T[k])
        Pt[k] = softmax(test["z"][k], T[k])
    Pv["A"], Pt["A"] = with_abstentions(Pv["A"], val["valid"]), with_abstentions(Pt["A"], test["valid"])

    # best C (YOLO boxes) chosen on validation NLL
    c_keys = [f"C yolo {v}" for v in VARIANTS]
    best_c = min(c_keys, key=lambda k: nll(Pv[k], yv))

    # D: fusion of A and B (and A + best C), weights on validation
    fus = {}
    w_lin = fit_linear(Pv["A"], Pv["B"], yv)
    fus["D linear A+B"] = (linear_pool(Pv["A"], Pv["B"], w_lin), linear_pool(Pt["A"], Pt["B"], w_lin), {"w_yolo": w_lin})
    w_ll, T_ll = fit_loglinear(Pv["A"], Pv["B"], yv)
    fus["D log-linear A+B"] = (softmax(loglinear_logits(Pv["A"], Pv["B"], w_ll), T_ll),
                               softmax(loglinear_logits(Pt["A"], Pt["B"], w_ll), T_ll), {"w_yolo": w_ll, "T_D": T_ll})
    pick = lambda P1, P2: entropy(P1) <= entropy(P2)
    fus["D entropy selection"] = (select(Pv["A"], Pv["B"], pick(Pv["A"], Pv["B"])),
                                  select(Pt["A"], Pt["B"], pick(Pt["A"], Pt["B"])), {})
    conf = lambda P1, P2: P1.max(1) >= P2.max(1)
    fus["D confidence selection"] = (select(Pv["A"], Pv["B"], conf(Pv["A"], Pv["B"])),
                                     select(Pt["A"], Pt["B"], conf(Pt["A"], Pt["B"])), {})
    w_ac, T_ac = fit_loglinear(Pv["A"], Pv[best_c], yv)
    fus[f"D log-linear A+{best_c}"] = (softmax(loglinear_logits(Pv["A"], Pv[best_c], w_ac), T_ac),
                                       softmax(loglinear_logits(Pt["A"], Pt[best_c], w_ac), T_ac), {"w_yolo": w_ac, "T_D": T_ac})

    # latency estimates from Phase 1 stage medians (ms)
    lat = json.loads(LATENCY.read_text())["results"]
    t_yolo = lat["YOLO11s fp32"]["e2e"]["median"]
    vb = lat["ViT-B/16 384 bf16"]
    t_vit_net = vb["pre"]["median"] + vb["fwd"]["median"] + vb["post"]["median"]
    t_vit = vb["e2e"]["median"]                        # measured end-to-end (a sum of stage medians underestimates it)
    crop_t = json.loads((ROI / "crop_time.json").read_text())

    # E: YOLO first, ViT + log-linear fusion only when YOLO is unsure
    PDv, PDt = fus["D log-linear A+B"][0], fus["D log-linear A+B"][1]
    def signals(P, nb):
        srt = np.sort(P, 1)
        return {"low confidence": 1 - srt[:, -1], "small margin": -(srt[:, -1] - srt[:, -2]),
                "boxes >= 0.25": nb.astype(float)}
    sv, st = signals(Pv["A"], val["n_boxes_025"]), signals(Pt["A"], test["n_boxes_025"])
    acc = lambda P, y: (P.argmax(1) == y)
    a_val_d, a_val_a = acc(PDv, yv), acc(Pv["A"], yv) & val["valid"]
    a_tst_d, a_tst_a = acc(PDt, yt), acc(Pt["A"], yt) & test["valid"]
    target = a_val_d.mean() - E_TOLERANCE
    e_curves, e_points = {}, {}
    for s in sv:
        taus = np.unique(np.concatenate([np.quantile(sv[s], np.linspace(0, 1, 201)), [np.inf]]))
        rows = []
        for tau in taus:
            cv, ct = sv[s] >= tau, st[s] >= tau
            rows.append((tau, cv.mean(), np.where(cv, a_val_d, a_val_a).mean(), ct.mean(), np.where(ct, a_tst_d, a_tst_a).mean()))
        rows = np.array(rows)
        e_curves[s] = rows
        ok = rows[rows[:, 2] >= target]
        e_points[s] = ok[ok[:, 1].argmin()] if len(ok) else rows[np.argmin(rows[:, 1] - rows[:, 2])]
    e_auroc = {s: {"val": auroc(sv[s], ~a_val_a), "test": auroc(st[s], ~a_tst_a)} for s in sv}
    best_sig = max(e_auroc, key=lambda s: e_auroc[s]["val"])
    tau_e = e_points[best_sig][0]
    call_t = st[best_sig] >= tau_e
    P_E = np.where(call_t[:, None], PDt, Pt["A"])

    # all systems on test
    systems = {"A YOLO11s": (Pt["A"], test["valid"], t_yolo), "B ViT-B/16 384": (Pt["B"], None, t_vit)}
    for k in [f"C yolo {v}" for v in VARIANTS]:
        systems[k] = (Pt[k], None, t_yolo + crop_t[k.split()[-1]] + t_vit_net)
    for k in [f"C gt {v}" for v in VARIANTS]:
        systems[k + " (oracle)"] = (Pt[k], None, None)
    for k, (_, P, _) in fus.items():   # fusion with C reuses C's ViT pass on the crop: same cost as C
        systems[k] = (P, None, systems[best_c][2] if best_c in k else t_yolo + t_vit)
    systems[f"E adaptive ({best_sig})"] = (P_E, test["valid"] | call_t, t_yolo + call_t.mean() * t_vit)

    dup = duplicated_test_files(ROOT / "results" / "audit" / "near_duplicates.csv")
    clean = np.array([f not in dup for f in test["files"]])
    correct_a = a_tst_a
    rep = {"temperatures_val": T, "best_C_on_val": best_c, "fusion_params_val": {k: v[2] for k, v in fus.items()},
           "latency_components_ms": {"yolo_e2e": t_yolo, "vit_e2e": t_vit, "vit_pre_fwd_post": t_vit_net, "crop": crop_t},
           "systems": {}}
    for name, (P, valid, ms) in systems.items():
        r = {"latency_ms_estimate": ms}
        corr = acc(P, yt) if valid is None else acc(P, yt) & valid
        for sub, mask in (("full", np.ones(len(yt), bool)), ("clean", clean)):
            met = classification_metrics(P[mask], yt[mask], make_of, None if valid is None else valid[mask])
            met.update({k: v for k, v in probabilistic_metrics(P[mask], yt[mask]).items() if k in ("nll", "ece")})
            if not name.startswith("A "):
                diff = corr[mask].astype(float) - correct_a[mask].astype(float)
                met["vs_A"] = {"difference": float(diff.mean()),
                               "bootstrap95": bootstrap_ci(lambda i: diff[i].mean(), len(diff), N_BOOT, SEED),
                               **mcnemar(corr[mask], correct_a[mask])}
            r[sub] = met
        r["correct"] = corr
        rep["systems"][name] = r

    # agreement analysis (A vs B, test)
    pa, pb = Pt["A"].argmax(1), Pt["B"].argmax(1)
    ca, cb = correct_a, acc(Pt["B"], yt)
    agree = (pa == pb) & test["valid"]
    cd = rep["systems"]["D log-linear A+B"]["correct"]
    rep["agreement"] = {
        "agreement_rate": float(agree.mean()),
        "accuracy_when_agree": float(ca[agree].mean()),
        "yolo_accuracy_when_disagree": float(ca[~agree].mean()), "vit_accuracy_when_disagree": float(cb[~agree].mean()),
        "fusion_accuracy_when_disagree": float(cd[~agree].mean()),
        "both_wrong_same_class": int((~ca & ~cb & agree).sum()),
        "auroc_disagreement_detects_yolo_error": auroc((~agree).astype(float), ~ca),
        "auroc_disagreement_detects_vit_error": auroc((~agree).astype(float), ~cb),
        "auroc_yolo_low_confidence_detects_yolo_error": auroc(1 - Pt["A"].max(1), ~ca),
        "auroc_vit_low_confidence_detects_vit_error": auroc(1 - Pt["B"].max(1), ~cb),
        "oracle_A_or_B": float((ca | cb).mean()),
        "oracle_A_or_B_or_bestC": float((ca | cb | rep["systems"][best_c]["correct"]).mean()),
        "note": "oracle = an upper bound that needs the true label to pick the model; not an achievable system",
    }
    rep["adaptive"] = {"signal_auroc_for_yolo_errors": e_auroc, "chosen_signal_on_val": best_sig,
                       "operating_points": {s: {"tau": float(p[0]), "vit_share_val": float(p[1]), "acc_val": float(p[2]),
                                                "vit_share_test": float(p[3]), "acc_test": float(p[4])}
                                            for s, p in e_points.items()},
                       "target_val_accuracy": float(target)}

    # failure taxonomy
    twin = lambda a, b: any(names[a] in g and names[b] in g for g in TWINS) and meta[a]["make"] != meta[b]["make"]
    def category(i, p):
        t = yt[i]
        if p < 0:
            return "no prediction"
        if test["files"][i] in dup:
            return "label conflict (duplicated photo)"
        if twin(t, p):
            return "badge twin"
        if meta[t]["make"] == meta[p]["make"]:
            return ("same model, other version" if meta[t]["model_family"] == meta[p]["model_family"]
                    else "same brand, other model")
        return "other brand"
    best_d = "D log-linear A+B"
    tax = {}
    for name in ["A YOLO11s", "B ViT-B/16 384", best_c, best_d]:
        P, valid, _ = systems[name]
        pred = np.where(valid, P.argmax(1), -1) if valid is not None else P.argmax(1)
        wrong = np.nonzero(pred != yt)[0]
        counts = {}
        for i in wrong:
            c = category(i, pred[i])
            counts[c] = counts.get(c, 0) + 1
        if name.startswith("C "):
            counts["of which YOLO box IoU < 0.5"] = int((test["iou"][wrong] < 0.5).sum())
        tax[name] = {"errors": len(wrong), **counts}
    rep["failure_taxonomy"] = tax

    for r in rep["systems"].values():
        r.pop("correct")
    (OUT / "metrics.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    write_md(rep)
    plot_roi(rep)
    plot_latency(rep, e_curves[best_sig], t_yolo, t_vit, best_sig)
    plot_adaptive(e_curves, e_points, rep)
    plot_failures(systems[best_d][0], test, yt, names, dup)
    print((OUT / "metrics.md").read_text(encoding="utf-8"))


def pct(x):
    return f"{100 * x:.2f}"


def write_md(rep: dict) -> None:
    L = ["# Phase 2 results\n", "All accuracies in % on the test set; latency = estimated end-to-end ms per image "
         "(sum of Phase 1 stage medians). Temperatures, weights and thresholds fitted on validation.\n",
         "| system | top-1 full | top-1 clean | top-5 | macro F1 | brand | NLL | ECE | vs A (full) [95 % CI] | McNemar p | ms |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for k, r in rep["systems"].items():
        f, c = r["full"], r["clean"]
        vs = (f"{100 * f['vs_A']['difference']:+.2f} [{100 * f['vs_A']['bootstrap95'][0]:+.2f}, {100 * f['vs_A']['bootstrap95'][1]:+.2f}]"
              if "vs_A" in f else "-")
        p = f"{f['vs_A']['p_exact']:.2g}" if "vs_A" in f else "-"
        ms = f"{r['latency_ms_estimate']:.1f}" if r["latency_ms_estimate"] else "-"
        L.append(f"| {k} | {pct(f['top1'])} | {pct(c['top1'])} | {pct(f['top5'])} | {pct(f['macro_f1'])} | "
                 f"{pct(f['brand_accuracy'])} | {f['nll']:.3f} | {pct(f['ece'])} | {vs} | {p} | {ms} |")
    L.append(f"\nBest C on validation NLL: **{rep['best_C_on_val']}**. Fusion parameters (val): "
             + "; ".join(f"{k}: " + ", ".join(f"{a} = {b:.3f}" for a, b in v.items()) for k, v in rep["fusion_params_val"].items() if v))
    L += ["\n## Agreement (YOLO vs ViT, test)\n"] + [f"- {k.replace('_', ' ')}: {pct(v) + ' %' if isinstance(v, float) and v <= 1 and 'auroc' not in k else (f'{v:.3f}' if isinstance(v, float) else v)}"
                                                    for k, v in rep["agreement"].items()]
    ad = rep["adaptive"]
    L += ["\n## Adaptive inference (E)\n", f"Target: validation accuracy >= {pct(ad['target_val_accuracy'])} % "
          "(always-fuse minus 0.25 pt). Signal chosen on validation AUROC: " + ad["chosen_signal_on_val"] + "\n",
          "| signal | AUROC val | AUROC test | ViT share val | ViT share test | top-1 val | top-1 test |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s, p in ad["operating_points"].items():
        a = ad["signal_auroc_for_yolo_errors"][s]
        L.append(f"| {s} | {a['val']:.3f} | {a['test']:.3f} | {pct(p['vit_share_val'])} | {pct(p['vit_share_test'])} | "
                 f"{pct(p['acc_val'])} | {pct(p['acc_test'])} |")
    L += ["\n## Failure taxonomy (test errors)\n"]
    cols = sorted({c for v in rep["failure_taxonomy"].values() for c in v if c != "errors"})
    L += ["| system | errors | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for k, v in rep["failure_taxonomy"].items():
        L.append(f"| {k} | {v['errors']} | " + " | ".join(str(v.get(c, 0)) for c in cols) + " |")
    (OUT / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_roi(rep: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(VARIANTS))
    s = rep["systems"]
    yb = [100 * s[f"C yolo {v}"]["full"]["top1"] for v in VARIANTS]
    gb = [100 * s[f"C gt {v} (oracle)"]["full"]["top1"] for v in VARIANTS]
    ax.bar(x - 0.2, yb, 0.38, color=C_HYB, label="YOLO box")
    ax.bar(x + 0.2, gb, 0.38, color=C_REF, label="true box (oracle)")
    for xi, a, b in zip(x, yb, gb):
        ax.text(xi - 0.2, a + 0.15, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, b + 0.15, f"{b:.1f}", ha="center", fontsize=8)
    for k, c, lab in (("B ViT-B/16 384", C_VIT, "ViT, full image"), ("A YOLO11s", C_YOLO, "YOLO alone")):
        v = 100 * s[k]["full"]["top1"]
        ax.axhline(v, color=c, lw=1.5, ls="--")
        ax.text(1.5, v + 0.06, f"{lab} {v:.2f}", color="#444444", fontsize=8, ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    refs = [100 * s[k]["full"]["top1"] for k in ("A YOLO11s", "B ViT-B/16 384")]
    ax.set_ylim(min(yb + gb + refs) - 2, max(yb + gb + refs) + 1.2)
    ax.set_xticks(x, ["tight crop", "crop +10 %", "crop +20 %", "letterbox +10 %", "background\nmasked +10 %"])
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_title("C: the full-image ViT applied to regions of interest (test)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.savefig(OUT / "roi_variants.png", dpi=150)
    plt.close(fig)


def plot_latency(rep: dict, curve, t_yolo, t_vit, sig) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(t_yolo + curve[:, 3] * t_vit, 100 * curve[:, 4], color=C_HYB, lw=1.5, alpha=0.6,
            label=f"E, all thresholds ({sig})")
    s = rep["systems"]
    short = {"A YOLO11s": "A  YOLO", "B ViT-B/16 384": "B  ViT", rep["best_C_on_val"]: "C  crop -> ViT",
             "D log-linear A+B": "D  fusion"}
    short.update({k: "E  adaptive" for k in s if k.startswith("E ")})
    pts = [(short[k], s[k]) for k in s if k in short]
    for k, r in pts:
        c = C_YOLO if k.startswith("A") else C_VIT if k.startswith("B") else C_HYB
        ax.scatter(r["latency_ms_estimate"], 100 * r["full"]["top1"], s=45, color=c, zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(k, (r["latency_ms_estimate"], 100 * r["full"]["top1"]), xytext=(6, -3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("estimated end-to-end latency, batch 1 (ms)")
    ax.set_ylabel("top-1 accuracy, test (%)")
    ax.set_title("Accuracy vs latency")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(OUT / "accuracy_vs_latency.png", dpi=150)
    plt.close(fig)


def plot_adaptive(curves, points, rep) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (s, cv), c in zip(curves.items(), (C_HYB, "#e07b00", C_REF)):
        o = np.argsort(cv[:, 3])
        ax.plot(100 * cv[o, 3], 100 * cv[o, 4], color=c, lw=2, label=f"{s} (AUROC {rep['adaptive']['signal_auroc_for_yolo_errors'][s]['test']:.2f})")
        p = points[s]
        ax.scatter(100 * p[3], 100 * p[4], color=c, s=40, zorder=3, edgecolor="white", lw=1.5)
    a, d = rep["systems"]["A YOLO11s"]["full"]["top1"], rep["systems"]["D log-linear A+B"]["full"]["top1"]
    ax.axhline(100 * a, color=C_YOLO, ls="--", lw=1)
    ax.axhline(100 * d, color=C_VIT, ls="--", lw=1)
    ax.text(50, 100 * a + 0.03, "YOLO alone", ha="center", va="bottom", fontsize=8, color="#444444")
    ax.text(50, 100 * d + 0.03, "always fuse (D)", ha="center", va="bottom", fontsize=8, color="#444444")
    ax.set_xlabel("share of test images sent to the ViT (%)")
    ax.set_ylabel("top-1 accuracy, test (%)")
    ax.set_title("E: YOLO first, ViT only when YOLO is unsure (dots: thresholds chosen on val)")
    ax.legend(loc="center right", fontsize=8)
    fig.savefig(OUT / "adaptive.png", dpi=150)
    plt.close(fig)


def plot_failures(P, test, y, names, dup) -> None:
    rng = np.random.default_rng(SEED)
    wrong = [i for i in np.nonzero(P.argmax(1) != y)[0] if test["files"][i] not in dup]
    pick = sorted(rng.choice(wrong, min(8, len(wrong)), replace=False))
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    for ax, i in zip(axes.flat, pick):
        ax.imshow(Image.open(DATA / "images" / "test" / test["files"][i]).convert("RGB"))
        ax.set_axis_off()
        ax.set_title(f"true: {names[y[i]]}\npred: {names[P[i].argmax()]} ({100 * P[i].max():.0f} %)", fontsize=8,
                     fontweight="normal", loc="left")
    fig.suptitle("Errors of the fused system D (random, label conflicts excluded)", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "failures.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
