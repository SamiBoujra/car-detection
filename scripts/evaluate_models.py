"""Phase 1 evaluation: the same metrics, test images and protocol for every model.

HOW TO RUN: click "Run Python File" in VS Code, after export_predictions.py. CPU only, ~2 min.

Protocol
  * Test images: all 8,000 ("full") and the "clean" subset without the test images whose photo also
    appears in train, val or elsewhere in test (see src/cardetector/duplicates.py).
  * ViT: P = softmax(logits / T).
  * YOLO: one prediction per image = the highest-scoring box. Its class scores s (independent
    sigmoids, read before NMS) are ranked for top-k; other boxes are NOT used as extra hypotheses.
    For probabilistic metrics, s is turned into a distribution P = softmax(logit(s) / T).
    No box above the evaluation threshold (0.001) = no prediction: wrong for top-k, uniform P.
  * T (temperature) is fitted on the validation split only; T = 1 is reported too.
  * Intervals: Wilson for proportions, percentile bootstrap (paired: same resampled images for both
    models) for differences and F1; McNemar exact test for paired top-1.

Outputs
  results/phase1/metrics.json   every number below + reliability bins
  results/phase1/metrics.md     tables
  results/phase1/per_class.csv  precision / recall / F1 per class and model (full test set)
  results/phase1/reliability.png, confusion_brand.png
  outputs/phase1/per_image_test.csv, confusion_<model>.csv   (large, not in git)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cardetector.duplicates import duplicated_test_files
from cardetector.evaluation import (bootstrap_ci, classification_metrics, confusion_matrix, fit_temperature, logit, macro_f1,
                                    mcnemar, per_class_scores, predictions, probabilistic_metrics, reliability,
                                    softmax, topk_hits, wilson, with_abstentions)

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section evaluate_models)
params = load_params("evaluate_models")
ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "predictions"
MODELS = {   # display name -> (folder in outputs/predictions, kind)
    "YOLO11s": ("yolo11s_cars", "yolo"),
    "ViT-B/16 384": ("vit_b16_384_improved", "vit"),
    "ViT-B/16 224": ("vit_b16_cars", "vit"),
}
PAIRS = [("YOLO11s", "ViT-B/16 384"), ("ViT-B/16 384", "ViT-B/16 224")]
N_BOOT = params["n_boot"]
SEED = params["seed"]
BINS = params["bins"]
OUT = ROOT / "results" / "phase1"
OUT_BIG = ROOT / "outputs" / "phase1"
COLORS = {"YOLO11s": "#257de0", "ViT-B/16 384": "#00b894", "ViT-B/16 224": "#9c9c9c"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": "#191919",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def load(folder: str, kind: str, split: str) -> dict:
    d = dict(np.load(PRED / folder / f"{split}.npz"))
    if kind == "yolo":
        d["z"] = logit(d["scores"])           # logits of the top box
        d["rank"] = d["scores"]               # ranking for top-k
        d["valid"] = d["n_boxes"] > 0
        d["raw_conf"] = d["scores"].max(1)    # the score Ultralytics reports for the box
    else:
        d["z"] = d["logits"]
        d["rank"] = d["logits"]
        d["valid"] = np.ones(len(d["labels"]), bool)
    return d


def summarise(times: np.ndarray) -> dict:
    return {"median": float(np.median(times)), "p95": float(np.percentile(times, 95)), "sd": float(times.std())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_BIG.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "data" / "stanford_cars" / "annotations" / "test.json").read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    makes = sorted({c["make"] for c in cats})
    make_of = np.array([makes.index(c["make"]) for c in cats])
    C = len(names)

    test = {m: load(f, k, "test") for m, (f, k) in MODELS.items()}
    val = {m: load(f, k, "val") for m, (f, k) in MODELS.items()}
    files, y = test["YOLO11s"]["files"], test["YOLO11s"]["labels"]
    for d in test.values():
        assert (d["files"] == files).all() and (d["labels"] == y).all(), "models were not run on the same images"
    for d in val.values():
        assert (d["files"] == val["YOLO11s"]["files"]).all()
    dup = duplicated_test_files(ROOT / "results" / "audit" / "near_duplicates.csv")
    subsets = {"full": np.ones(len(y), bool), "clean": np.array([f not in dup for f in files])}

    report: dict = {"protocol": __doc__.split("Outputs")[0].strip(),
                    "subsets": {k: int(v.sum()) for k, v in subsets.items()}, "models": {}, "pairs": {}}
    P_cal, correct = {}, {}
    for m, d in test.items():
        v = val[m]
        T = fit_temperature(v["z"][v["valid"]], v["labels"][v["valid"]])
        P1 = with_abstentions(softmax(d["z"]), d["valid"])
        PT = with_abstentions(softmax(d["z"], T), d["valid"])
        P_cal[m] = PT
        correct[m] = topk_hits(d["rank"], y, 1, d["valid"])
        r = {"temperature_from_val": T}
        for s, mask in subsets.items():
            yy, rank, valid = y[mask], d["rank"][mask], d["valid"][mask]
            met = classification_metrics(rank, yy, make_of, valid)
            n = int(mask.sum())
            met["top1_wilson95"] = wilson(round(met["top1"] * n), n)
            met["top5_wilson95"] = wilson(round(met["top5"] * n), n)
            pred = predictions(rank, valid)               # computed once; the bootstrap only re-counts
            met["macro_f1_bootstrap95"] = bootstrap_ci(lambda i: macro_f1(pred[i], yy[i], C), n, N_BOOT, SEED)
            met["uncalibrated_T1"] = {k: x for k, x in probabilistic_metrics(P1[mask], yy, BINS).items() if k != "reliability"}
            met["temperature_scaled"] = {k: x for k, x in probabilistic_metrics(PT[mask], yy, BINS).items() if k != "reliability"}
            if "raw_conf" in d:
                met["raw_box_score_ece"] = reliability(d["raw_conf"][mask], correct[m][mask], BINS)["ece"]
            r[s] = met
        r["reliability_full"] = {"T1": probabilistic_metrics(P1, y, BINS)["reliability"],
                                 "T": probabilistic_metrics(PT, y, BINS)["reliability"]}
        tim = {k[2:-3]: summarise(d[k]) for k in d if k.startswith("t_") and k.endswith("_ms")}
        tim["note"] = "per-image times recorded during export (batch 1, single process); see latency.json for the controlled benchmark"
        r["timing_ms_during_export"] = tim
        if MODELS[m][1] == "yolo":
            r["detections_protocol"] = {
                "images_without_box": int((d["n_boxes"] == 0).sum()),
                "images_with_more_than_1_box_score_ge_0.001": int((d["n_boxes"] > 1).sum()),
                "images_with_more_than_1_box_score_ge_0.25": int((d["n_boxes_025"] > 1).sum()),
                "images_without_box_score_ge_0.25": int((d["n_boxes_025"] == 0).sum()),
                "top1_on_images_with_several_boxes_ge_0.25": float(correct[m][d["n_boxes_025"] > 1].mean())
                if (d["n_boxes_025"] > 1).any() else None,
                "pre_nms_top_anchor_equals_predict_top_box": int(d["agrees"].sum()),
            }
        report["models"][m] = r
        cm = confusion_matrix(predictions(d["rank"], d["valid"]), y, C)
        np.savetxt(OUT_BIG / f"confusion_{MODELS[m][0]}.csv", cm, fmt="%d", delimiter=",",
                   header="rows = true class, columns = predicted class (last column = no prediction), class order = categories sorted by id")

    for a, b in PAIRS:
        rp = {}
        for s, mask in subsets.items():
            ca, cb = correct[a][mask], correct[b][mask]
            diff = ca.astype(float) - cb.astype(float)
            rp[s] = {"top1_difference": float(diff.mean()),
                     "bootstrap95": bootstrap_ci(lambda i: diff[i].mean(), len(diff), N_BOOT * 5, SEED),
                     **mcnemar(ca, cb)}
        report["pairs"][f"{a} vs {b}"] = rp
    either = correct["YOLO11s"] | correct["ViT-B/16 384"]
    report["oracle_selection_yolo_vit384_top1"] = {"full": float(either.mean()), "note": "upper bound: needs the true label to pick the model; not an achievable ensemble"}

    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_tables(report, names)
    write_per_class(test, y, names, C)
    write_per_image(test, files, y, names, subsets["clean"])
    plot_reliability(report)
    plot_brand_confusion(test, y, make_of, makes)
    print((OUT / "metrics.md").read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def write_tables(rep: dict, names: list[str]) -> None:
    L = [f"# Phase 1 results\n\nTest images: full = {rep['subsets']['full']}, clean = {rep['subsets']['clean']} "
         "(without photos duplicated in train/val/test). All numbers in %, except NLL, Brier and T.\n"]
    for s in ("full", "clean"):
        L += [f"\n## Classification, {s} test set\n",
              "| model | top-1 [95 % CI] | top-3 | top-5 | balanced acc. | macro F1 [95 % CI] | weighted F1 | brand | no prediction |",
              "|---|---|---:|---:|---:|---|---:|---:|---:|"]
        for m, r in rep["models"].items():
            x = r[s]
            L.append(f"| {m} | {pct(x['top1'])} [{pct(x['top1_wilson95'][0])}, {pct(x['top1_wilson95'][1])}] | {pct(x['top3'])} | "
                     f"{pct(x['top5'])} | {pct(x['balanced_accuracy'])} | {pct(x['macro_f1'])} "
                     f"[{pct(x['macro_f1_bootstrap95'][0])}, {pct(x['macro_f1_bootstrap95'][1])}] | {pct(x['weighted_f1'])} | "
                     f"{pct(x['brand_accuracy'])} | {x['no_prediction']} |")
    L += ["\n## Calibration, full test set\n",
          "| model | T (val) | NLL (T=1) | NLL (T) | Brier (T=1) | Brier (T) | ECE (T=1) | ECE (T) | mean conf. (T) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, r in rep["models"].items():
        u, t = r["full"]["uncalibrated_T1"], r["full"]["temperature_scaled"]
        L.append(f"| {m} | {r['temperature_from_val']:.3f} | {u['nll']:.3f} | {t['nll']:.3f} | {u['brier']:.4f} | "
                 f"{t['brier']:.4f} | {pct(u['ece'])} | {pct(t['ece'])} | {pct(t['mean_confidence'])} |")
    if "raw_box_score_ece" in rep["models"]["YOLO11s"]["full"]:
        L.append(f"\nYOLO raw box score used as confidence: ECE {pct(rep['models']['YOLO11s']['full']['raw_box_score_ece'])} %.")
    L += ["\n## Paired comparisons (top-1)\n", "| pair | test set | difference [95 % bootstrap CI] | only A right | only B right | McNemar exact p |",
          "|---|---|---|---:|---:|---:|"]
    for k, rp in rep["pairs"].items():
        for s, x in rp.items():
            L.append(f"| {k} | {s} | {100 * x['top1_difference']:+.2f} [{100 * x['bootstrap95'][0]:+.2f}, "
                     f"{100 * x['bootstrap95'][1]:+.2f}] | {x['only_a']} | {x['only_b']} | {x['p_exact']:.2g} |")
    o = rep["oracle_selection_yolo_vit384_top1"]
    L.append(f"\nOracle model selection (YOLO or ViT-384, whichever is right): {pct(o['full'])} %. {o['note']}.")
    dp = rep["models"]["YOLO11s"]["detections_protocol"]
    L += ["\n## YOLO: detections per image\n"] + [f"- {k.replace('_', ' ')}: {v if not isinstance(v, float) else pct(v) + ' %'}" for k, v in dp.items()]
    L += ["\n## Per-image times recorded during export (ms, median / P95)\n", "| model | stage | median | P95 | SD |", "|---|---|---:|---:|---:|"]
    for m, r in rep["models"].items():
        for st, v in r["timing_ms_during_export"].items():
            if st != "note":
                L.append(f"| {m} | {st} | {v['median']:.2f} | {v['p95']:.2f} | {v['sd']:.2f} |")
    L.append("\nThese are by-products of the export run. The controlled comparison is in latency.md.")
    (OUT / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_per_class(test: dict, y: np.ndarray, names: list[str], C: int) -> None:
    pcs = {m: per_class_scores(confusion_matrix(predictions(d["rank"], d["valid"]), y, C)) for m, d in test.items()}
    with open(OUT / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "support"] + [f"{m} {k}" for m in pcs for k in ("precision", "recall", "f1")])
        for c in range(C):
            w.writerow([names[c], int(pcs["YOLO11s"]["support"][c])] +
                       [f"{pcs[m][k][c]:.4f}" for m in pcs for k in ("precision", "recall", "f1")])


def write_per_image(test: dict, files, y, names, clean) -> None:
    with open(OUT_BIG / "per_image_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["file", "true", "clean"]
        for m in test:
            cols += [f"{m} pred", f"{m} conf", f"{m} correct", f"{m} top5"]
        w.writerow(cols)
        P = {m: softmax(d["z"]) for m, d in test.items()}
        for i, fn in enumerate(files):
            row = [fn, names[y[i]], bool(clean[i])]
            for m, d in test.items():
                if not d["valid"][i]:
                    row += ["", "", False, ""]
                    continue
                order = np.argsort(-d["rank"][i])[:5]
                conf = d["raw_conf"][i] if "raw_conf" in d else P[m][i, order[0]]
                row += [names[order[0]], f"{conf:.4f}", bool(order[0] == y[i]), " | ".join(names[j] for j in order)]
            w.writerow(row)


def plot_reliability(rep: dict) -> None:
    fig, axes = plt.subplots(1, len(rep["models"]), figsize=(4.2 * len(rep["models"]), 4.0), sharey=True)
    for ax, (m, r) in zip(axes, rep["models"].items()):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--", label="perfect calibration")
        for key, ls, lab in (("T1", ":", "T = 1"), ("T", "-", f"T = {r['temperature_from_val']:.2f} (val)")):
            rel = r["reliability_full"][key]
            n = np.array(rel["count"])
            keep = n >= 20                                   # hide bins with too few images to read
            ax.plot(np.array(rel["confidence"])[keep], np.array(rel["accuracy"])[keep], ls, marker="o", ms=4,
                    lw=2, color=COLORS[m], label=f"{lab}, ECE {100 * r['full']['uncalibrated_T1' if key == 'T1' else 'temperature_scaled']['ece']:.1f} %")
        ax.set_title(m)
        ax.set_xlabel("confidence (top class)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Reliability on the test set (bins with at least 20 images)", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "reliability.png", dpi=150)
    plt.close(fig)


def plot_brand_confusion(test: dict, y, make_of, makes) -> None:
    show = ["YOLO11s", "ViT-B/16 384"]
    B = len(makes)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4))
    mats = []
    for m in show:
        d = test[m]
        pred = predictions(d["rank"], d["valid"])
        mat = np.zeros((B, B))
        ok = pred >= 0
        np.add.at(mat, (make_of[y[ok]], make_of[pred[ok]]), 1)
        np.fill_diagonal(mat, 0)                       # errors only: the diagonal (~97 %) hides everything else
        mats.append(mat)
    vmax = max(x.max() for x in mats)
    for ax, m, mat in zip(axes, show, mats):
        im = ax.imshow(np.where(mat > 0, mat, np.nan), cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(B), makes, rotation=90, fontsize=6)
        ax.set_yticks(range(B), makes, fontsize=6)
        ax.grid(False)
        ax.set_title(f"{m}: images of brand (row) predicted as another brand (column)", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.6, label="test images")
    fig.savefig(OUT / "confusion_brand.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
