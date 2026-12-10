"""Phase 6: faithfulness, localisation, agreement and stability of the explanation maps; feature-space analysis.

HOW TO RUN: click "Run Python File" in VS Code, after run_explain.py. CPU, ~2 min. Methods: docs/phase6_explainability.md.

Outputs (results/phase6/): metrics.md, metrics.json, gallery.png, deletion.png, stability.png, pca.png, retrieval.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cardetector.degradations import to_working_resolution
from cardetector.duplicates import duplicated_test_files
from cardetector.evaluation import bootstrap_ci, wilson
from cardetector.explain import box_share, spearman, top_iou

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section evaluate_explain)
params = load_params("evaluate_explain")
ROOT = Path(__file__).resolve().parents[1]
CHECK = False                 # True: read outputs/phase6_check (run_explain.py with LIMIT), write results/phase6_check
IN = ROOT / "outputs" / ("phase6_check" if CHECK else "phase6")
OUT = ROOT / "results" / ("phase6_check" if CHECK else "phase6")
DATA = ROOT / "data" / "stanford_cars"
PRED = ROOT / "outputs" / "predictions"
K = params["k"]                        # neighbours for retrieval
N_BOOT = params["n_boot"]
GALLERY = {"random": 2, "yolo_error": 2, "vit_error": 2}       # images per set in gallery.png
N_QUERIES = 3                 # retrieval.png
SEED = params["seed"]

MODELS = {"yolo": ["yolo_gradcam", "yolo_hirescam", "yolo_occlusion"], "vit": ["vit_rollout", "vit_gradattn", "vit_occlusion"]}
METHODS = MODELS["yolo"] + MODELS["vit"]
LABEL = {"yolo_gradcam": "YOLO Grad-CAM", "yolo_hirescam": "YOLO HiResCAM", "yolo_occlusion": "YOLO occlusion", "vit_rollout": "ViT rollout",
         "vit_gradattn": "ViT grad-attention", "vit_occlusion": "ViT occlusion"}
# colour follows the kind of method, the same in every figure
COL = {"yolo_hirescam": "#257de0", "vit_gradattn": "#257de0", "yolo_gradcam": "#6a4ce2", "yolo_occlusion": "#f47230", "vit_occlusion": "#f47230",
       "vit_rollout": "#00b894"}
GREY = "#8c8c8c"
PAIRS = [("yolo_hirescam", "yolo_occlusion"), ("yolo_gradcam", "yolo_occlusion"), ("yolo_gradcam", "yolo_hirescam"),
         ("vit_gradattn", "vit_occlusion"), ("vit_rollout", "vit_occlusion"), ("vit_rollout", "vit_gradattn"),
         ("yolo_occlusion", "vit_occlusion"), ("yolo_hirescam", "vit_gradattn")]
BODIES = ["Sedan", "SUV", "Convertible", "Coupe", "Pickup", "Hatchback", "Van / Minivan"]   # the rest -> "Other"
BODY_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": "#191919",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


# statistics
def mean_ci(x: np.ndarray, seed: int = SEED) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"mean": float("nan"), "ci": [float("nan")] * 2, "n": 0}
    return {"mean": float(x.mean()), "ci": list(bootstrap_ci(lambda i: x[i].mean(), len(x), N_BOOT, seed)), "n": int(len(x))}


def diff_ci(a: np.ndarray, b: np.ndarray, seed: int = SEED) -> dict:
    """Unpaired: mean(a) - mean(b), each group resampled on its own."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return {"diff": float("nan"), "ci": [float("nan")] * 2, "n": [int(len(a)), int(len(b))]}
    rng = np.random.default_rng(seed)
    v = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(N_BOOT)]
    return {"diff": float(a.mean() - b.mean()), "ci": [float(np.quantile(v, .025)), float(np.quantile(v, .975))],
            "n": [int(len(a)), int(len(b))]}


def fmt(r: dict, key: str = "mean", d: int = 3) -> str:
    return f"{r[key]:.{d}f} [{r['ci'][0]:.{d}f}, {r['ci'][1]:.{d}f}]"


# maps
def curves(d, name: str) -> np.ndarray:
    c = d[f"del_{name}"].astype(float)
    return c / c[:, :1]                                   # p_k / p_0


def box_excess(m64: np.ndarray, box, shape) -> tuple[float, float]:
    """(map mass inside the true box, box share of the image area), on a 256 x 256 copy of the 64 x 64 map."""
    H, W = shape
    m = np.kron(m64.astype(np.float32), np.ones((4, 4), np.float32))
    x1, y1, x2, y2 = np.clip(box, 0, [W, H, W, H]) * np.array([256 / W, 256 / H] * 2)
    return box_share(m, (x1, y1, x2, y2))


def localisation(d) -> dict:
    inside = {m: np.array([box_excess(mp, b, s)[0] for mp, b, s in zip(d[f"map_{m}"], d["box"], d["shape"])]) for m in METHODS}
    area = np.array([box_excess(np.ones((64, 64)), b, s)[1] for b, s in zip(d["box"], d["shape"])])
    return inside, area


# feature space
def knn(train: np.ndarray, test: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Cosine neighbours after centring on the training mean (the features are mostly positive, so raw
    cosines would all be close to 1)."""
    mu = train.mean(0)
    tr = train - mu; tr /= np.linalg.norm(tr, axis=1, keepdims=True)
    te = test - mu; te /= np.linalg.norm(te, axis=1, keepdims=True)
    idx, sim = [], []
    for i in range(0, len(te), 1000):
        s = te[i:i + 1000] @ tr.T
        j = np.argpartition(-s, k, 1)[:, :k]
        o = np.argsort(-np.take_along_axis(s, j, 1), 1)
        idx.append(np.take_along_axis(j, o, 1)); sim.append(np.take_along_axis(s, np.take_along_axis(j, o, 1), 1))
    return np.concatenate(idx), np.concatenate(sim)


def vote(nlab: np.ndarray) -> np.ndarray:
    """Majority of the k neighbour labels; ties go to the tied class with the nearest neighbour."""
    out = np.empty(len(nlab), int)
    for i, row in enumerate(nlab):
        vals, cnt = np.unique(row, return_counts=True)
        best = set(vals[cnt == cnt.max()])
        out[i] = next(c for c in row if c in best)
    return out


def retrieval_metrics(nlab, y, make_of, body_of) -> dict:
    n = len(y)
    one, maj = nlab[:, 0] == y, vote(nlab) == y
    brand = (make_of[nlab] == make_of[y][:, None]).mean(1)
    spec = body_of[y] != "Unspecified"
    body = (body_of[nlab] == body_of[y][:, None]).mean(1)[spec]
    return {"1nn_acc": float(one.mean()), "1nn_ci": list(wilson(int(one.sum()), n)),
            f"{K}nn_acc": float(maj.mean()), f"{K}nn_ci": list(wilson(int(maj.sum()), n)),
            "brand_purity": mean_ci(brand), "body_purity": mean_ci(body), "n": int(n)}


def pca2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x - x.mean(0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T, (s ** 2 / (s ** 2).sum())[:2]


# figures
def load_work(folder: str, f: str) -> np.ndarray:
    from PIL import Image
    return to_working_resolution(np.asarray(Image.open(DATA / "images" / folder / f).convert("RGB")))[0]


def spotlight(img: np.ndarray, m64: np.ndarray) -> np.ndarray:
    """The image dimmed where the map is low: brightness 0.15 + 0.85 * map / max(map)."""
    import cv2
    m = cv2.resize(m64.astype(np.float32), img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    m = m / m.max() if m.max() > 0 else m
    return (img * (0.15 + 0.85 * m[..., None])).astype(np.uint8)


def plot_gallery(d, names, out: Path) -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for kind, n in GALLERY.items():
        pool = np.nonzero(d["kind"] == kind)[0]
        if kind == "random":
            pool = pool[(d["yolo_pred"][pool] == d["labels"][pool]) & (d["vit_pred"][pool] == d["labels"][pool])]
        rows += list(rng.choice(pool, min(n, len(pool)), replace=False))
    fig, axes = plt.subplots(len(rows), 1 + len(METHODS), figsize=(2.1 * (1 + len(METHODS)), 2.15 * len(rows)), squeeze=False)
    for r, i in enumerate(rows):
        img = load_work("test", str(d["files"][i]))
        x1, y1, x2, y2 = d["box"][i]
        axes[r, 0].imshow(img)
        axes[r, 0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#f2a600", lw=1.2))
        mark = lambda p: "correct" if p == d["labels"][i] else f"wrong: {names[p]}"
        axes[r, 0].set_title(f"{names[d['labels'][i]]}\nYOLO {mark(d['yolo_pred'][i])}\nViT {mark(d['vit_pred'][i])}",
                             fontsize=6, fontweight="normal")
        for c, m in enumerate(METHODS, 1):
            axes[r, c].imshow(spotlight(img, d[f"map_{m}"][i]))
            if r == 0:
                axes[r, c].set_title(LABEL[m], fontsize=8)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.suptitle("Explanation maps (bright = important); box = true car box", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out, dpi=150); plt.close(fig)


def plot_deletion(d, mask, out: Path) -> None:
    x = np.linspace(0, 1, d["del_yolo_random"].shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (who, ms) in zip(axes, MODELS.items()):
        for m in ms:
            ax.plot(x, curves(d, m)[mask].mean(0), color=COL[m], lw=2, label=LABEL[m])
        ax.plot(x, curves(d, f"{who}_random")[mask].mean(0), color=GREY, lw=2, ls="--", label="random order")
        ax.set_title("YOLO11s" if who == "yolo" else "ViT-B/16")
        ax.set_xlabel("share of the image greyed (most important cells first)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("p(predicted class) / p at start")
    fig.savefig(out, dpi=150); plt.close(fig)


def plot_stability(stab: dict, out: Path) -> None:
    degs = list(next(iter(stab.values())))
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    w = 0.8 / len(degs)
    dcol = ["#257de0", "#f47230", "#00b894"]
    for j, dg in enumerate(degs):
        v = [stab[m][dg]["spearman"] for m in METHODS]
        xs = np.arange(len(METHODS)) + (j - (len(degs) - 1) / 2) * w
        ax.bar(xs, [r["mean"] for r in v], w * 0.92, color=dcol[j], label=dg,
               yerr=np.array([[r["mean"] - r["ci"][0], r["ci"][1] - r["mean"]] for r in v]).T, error_kw={"lw": 0.8})
    ax.set_xticks(range(len(METHODS)), [LABEL[m] for m in METHODS])
    ax.set_ylabel("Spearman: clean vs degraded map")
    ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.set_title("Stability of the maps under degradation (random set, 95 % CI)")
    fig.savefig(out, dpi=150); plt.close(fig)


def plot_pca(emb: dict, body_of, out: Path) -> None:
    fig, axes = plt.subplots(1, len(emb), figsize=(4.6 * len(emb), 4), squeeze=False)
    for ax, (who, (x, y)) in zip(axes[0], emb.items()):
        z, ev = pca2(x)
        b = body_of[y]
        other = ~np.isin(b, BODIES)
        ax.scatter(*z[other].T, s=3, color="#cccccc", label="Other", rasterized=True)
        for name, c in zip(BODIES, BODY_COL):
            k = b == name
            ax.scatter(*z[k].T, s=3, color=c, label=name, alpha=0.7, rasterized=True)
        ax.set_title(f"{who}: PCA of test embeddings")
        ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, -1].legend(markerscale=4, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(out, dpi=150); plt.close(fig)


def plot_retrieval(nn: dict, test_files, train_files, y, ytr, names, out: Path) -> None:
    rng = np.random.default_rng(SEED)
    q = rng.choice(len(y), N_QUERIES, replace=False)
    rows = [(who, i) for i in q for who in nn]
    n = 5
    fig, axes = plt.subplots(len(rows), n + 1, figsize=(1.8 * (n + 1), 1.6 * len(rows)), squeeze=False)
    for r, (who, i) in enumerate(rows):
        axes[r, 0].imshow(load_work("test", str(test_files[i])))
        axes[r, 0].set_title(f"{who} query\n{names[y[i]][:26]}", fontsize=6, fontweight="bold")
        for c in range(n):
            j = nn[who][i, c]
            axes[r, c + 1].imshow(load_work("train", str(train_files[j])))
            axes[r, c + 1].set_title("same model" if ytr[j] == y[i] else names[ytr[j]][:24], fontsize=6,
                                     fontweight="bold" if ytr[j] == y[i] else "normal")
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.suptitle("Nearest training images (cosine), 5 of 10", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out, dpi=130); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(IN / "explain.npz"))
    cats = sorted(json.loads((DATA / "annotations" / "test.json").read_text(encoding="utf-8"))["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    makes = sorted({c["make"] for c in cats})
    make_of = np.array([makes.index(c["make"]) for c in cats])
    body_of = np.array([c["body_coarse"] for c in cats])
    rnd = d["kind"] == "random"
    res = {"n_images": {str(k): int((d["kind"] == k).sum()) for k in np.unique(d["kind"])}}

    # 1. faithfulness (deletion), random set
    auc = {m: curves(d, m).mean(1) for m in METHODS + ["yolo_random", "vit_random"]}
    res["deletion"] = {}
    for who, ms in MODELS.items():
        r = auc[f"{who}_random"]
        res["deletion"][f"{who}_random"] = mean_ci(r[rnd])
        for m in ms:
            a, rr = auc[m][rnd], r[rnd]
            res["deletion"][m] = {**mean_ci(a), "minus_random": {"mean": float((a - rr).mean()),
                                  "ci": list(bootstrap_ci(lambda i: (a - rr)[i].mean(), len(a), N_BOOT, SEED))},
                                  "share_better_than_random": float((a < rr).mean())}

    # 2. car vs background (true box)
    inside, area = localisation(d)
    res["box"] = {"area_share": mean_ci(area[rnd])}
    for m in METHODS:
        ex = inside[m][rnd] - area[rnd]
        res["box"][m] = {"inside": mean_ci(inside[m][rnd]), "excess": mean_ci(ex), "n_empty_maps": int(np.isnan(inside[m][rnd]).sum())}

    # 3. agreement between maps, random set; reference: the same pair on two DIFFERENT images
    g = {m: d[f"grid_{m}"][rnd] for m in METHODS}
    perm = np.random.default_rng(SEED).permutation(int(rnd.sum()))
    perm = np.where(perm == np.arange(len(perm)), np.roll(perm, 1), perm)
    res["agreement"] = {}
    for a, b in PAIRS:
        s = np.array([spearman(x, y) for x, y in zip(g[a], g[b])])
        s0 = np.array([spearman(x, y) for x, y in zip(g[a], g[b][perm])])
        res["agreement"][f"{a} vs {b}"] = {"same_image": mean_ci(s), "different_images": mean_ci(s0),
                                          "top16_iou": mean_ci(np.array([top_iou(x, y) for x, y in zip(g[a], g[b])]))}

    # 4. stability under degradation (random set; maps of the degraded image for the clean prediction)
    settings = json.loads(str(d["settings"]))
    res["stability"] = {m: {} for m in METHODS}
    res["prediction_change"] = {}
    for dg in settings["stability"]:
        for who in MODELS:
            res["prediction_change"].setdefault(dg, {})[who] = float((d[f"stab_{dg}_{who}_pred"] != d[f"{who}_pred"][rnd]).mean())
        for m in METHODS:
            sd = d[f"stab_{dg}_grid_{m}"]
            res["stability"][m][dg] = {"spearman": mean_ci(np.array([spearman(x, y) for x, y in zip(g[m], sd)])),
                                       "top16_iou": mean_ci(np.array([top_iou(x, y) for x, y in zip(g[m], sd)]))}

    # 5. correct vs incorrect predictions, all images (error sets are over-sampled on purpose)
    res["correct_vs_wrong"] = {}
    for who, ms in MODELS.items():
        ok = d[f"{who}_pred"] == d["labels"]
        for m in ms:
            res["correct_vs_wrong"][m] = {
                "deletion_auc": diff_ci(auc[m][ok], auc[m][~ok]),
                "deletion_minus_random": diff_ci((auc[m] - auc[f"{who}_random"])[ok], (auc[m] - auc[f"{who}_random"])[~ok]),
                "box_excess": diff_ci((inside[m] - area)[ok], (inside[m] - area)[~ok])}

    # 6. feature space
    dup = duplicated_test_files(ROOT / "results" / "audit" / "near_duplicates.csv")
    vtr, vte = np.load(PRED / "vit_b16_384_improved" / "train.npz"), np.load(PRED / "vit_b16_384_improved" / "test.npz")
    emb = {"ViT": (vtr["features"].astype(np.float32), vte["features"].astype(np.float32), vtr["files"], vte["files"])}
    if (IN / "yolo_embed_train.npz").exists():
        ytr, yte = np.load(IN / "yolo_embed_train.npz"), np.load(IN / "yolo_embed_test.npz")
        emb = {"YOLO": (ytr["features"].astype(np.float32), yte["features"].astype(np.float32), ytr["files"], yte["files"]), **emb}
    res["retrieval"], nn, pca_in = {}, {}, {}
    for who, (ftr, fte, files_tr, files_te) in emb.items():
        assert (files_tr == vtr["files"]).all() and (files_te == vte["files"]).all(), "embedding file order differs"
        keep = np.array([f not in dup for f in files_te])
        idx, _ = knn(ftr, fte[keep], K)
        nn[who] = idx
        res["retrieval"][who] = {**retrieval_metrics(vtr["labels"][idx], vte["labels"][keep], make_of, body_of), "dim": int(ftr.shape[1])}
        pca_in[who] = (fte[keep], vte["labels"][keep])
    ytest = vte["labels"][keep]
    p_make = np.bincount(make_of[vtr["labels"]], minlength=len(makes)) / len(vtr["labels"])
    btr = body_of[vtr["labels"]]
    spec = body_of[ytest] != "Unspecified"
    res["retrieval"]["chance"] = {"brand_purity": float(p_make[make_of[ytest]].mean()),
                                  "body_purity": float(np.mean([(btr == b).mean() for b in body_of[ytest][spec]]))}

    # figures
    plot_gallery(d, names, OUT / "gallery.png")
    plot_deletion(d, rnd, OUT / "deletion.png")
    plot_stability(res["stability"], OUT / "stability.png")
    plot_pca(pca_in, body_of, OUT / "pca.png")
    plot_retrieval(nn, vte["files"][keep], vtr["files"], ytest, vtr["labels"], names, OUT / "retrieval.png")

    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    write_md(res, settings)
    print(f"done: {OUT.relative_to(ROOT)}")


def write_md(res: dict, settings: dict) -> None:
    L = ["# Phase 6 results: explainability and feature space", "",
         f"Images: {', '.join(f'{k} {v}' for k, v in res['n_images'].items())}. 95 % bootstrap CIs ({N_BOOT} resamples) unless stated. Method details: docs/phase6_explainability.md.", "",
         "## 1. Faithfulness: deletion test (random set)", "",
         "AUC = mean of p_k / p_0 while the 8 x 8 cells are greyed in the map's order (lower = more faithful).", "",
         "| method | deletion AUC | minus random order | images better than random |", "|---|---|---|---|"]
    for who, ms in MODELS.items():
        L.append(f"| {who.upper()} random order | {fmt(res['deletion'][f'{who}_random'])} | | |")
        for m in ms:
            r = res["deletion"][m]
            L.append(f"| {LABEL[m]} | {fmt(r)} | {fmt(r['minus_random'])} | {r['share_better_than_random']:.0%} |")
    L += ["", "Occlusion is partly circular here (its map is built from single-cell deletions): a reference, not a competitor.", "",
          "## 2. Car vs background (true box, random set)", "",
          f"Box share of the image area (= mass inside for a uniform map): {fmt(res['box']['area_share'])}", "",
          "| method | map mass inside the box | excess over area share | empty maps |", "|---|---|---|---|"]
    for m in METHODS:
        r = res["box"][m]
        L.append(f"| {LABEL[m]} | {fmt(r['inside'])} | {fmt(r['excess'])} | {r['n_empty_maps']} |")
    L += ["", "## 3. Agreement between maps (Spearman on the 8 x 8 grid, random set)", "",
          "'Different images' pairs each map with the other method's map of another image: the agreement explained by "
          "a common layout (cars near the centre) alone.", "",
          "| pair | same image | different images | top-16 cell IoU |", "|---|---|---|---|"]
    for k, r in res["agreement"].items():
        a, b = k.split(" vs ")
        L.append(f"| {LABEL[a]} vs {LABEL[b]} | {fmt(r['same_image'])} | {fmt(r['different_images'])} | {fmt(r['top16_iou'])} |")
    degs = list(settings["stability"])
    L += ["", "## 4. Stability under degradation (random set)", "",
          "Spearman between the map of the clean image and of the degraded image, same target class. "
          f"Degradations: {settings['stability']}.", "",
          "| method | " + " | ".join(degs) + " |", "|---|" + "---|" * len(degs)]
    for m in METHODS:
        L.append(f"| {LABEL[m]} | " + " | ".join(fmt(res['stability'][m][dg]['spearman'], d=2) for dg in degs) + " |")
    L += ["", "Share of images whose prediction changes: " + "; ".join(
        f"{dg}: YOLO {v['yolo']:.0%}, ViT {v['vit']:.0%}" for dg, v in res["prediction_change"].items()), "",
          "## 5. Correct vs wrong predictions (all images)", "",
          "Difference correct − wrong (unpaired bootstrap). The error sets are over-sampled; correct images come mostly "
          "from the random set, so the groups also differ in difficulty.", "",
          "| method | n correct / wrong | deletion AUC | deletion − random | box excess |", "|---|---|---|---|---|"]
    for m, r in res["correct_vs_wrong"].items():
        L.append(f"| {LABEL[m]} | {r['deletion_auc']['n'][0]} / {r['deletion_auc']['n'][1]} | {fmt(r['deletion_auc'], 'diff')} | "
                 f"{fmt(r['deletion_minus_random'], 'diff')} | {fmt(r['box_excess'], 'diff')} |")
    rr = res["retrieval"]
    L += ["", "## 6. Feature space: nearest training images (clean test set)", "",
          f"Cosine after centring on the training mean; {K} neighbours; brand / body purity = share of the {K} neighbours "
          "with the query's brand / body type (body: 'Unspecified' queries excluded). Accuracy CIs: Wilson.", "",
          f"| embedding | dim | 1-NN accuracy | {K}-NN vote accuracy | brand purity | body purity |", "|---|---|---|---|---|---|"]
    for who in [w for w in rr if w != "chance"]:
        r = rr[who]
        L.append(f"| {who} | {r['dim']} | {r['1nn_acc']:.4f} [{r['1nn_ci'][0]:.4f}, {r['1nn_ci'][1]:.4f}] | "
                 f"{r[f'{K}nn_acc']:.4f} [{r[f'{K}nn_ci'][0]:.4f}, {r[f'{K}nn_ci'][1]:.4f}] | {fmt(r['brand_purity'])} | {fmt(r['body_purity'])} |")
    L.append(f"| chance | | | | {rr['chance']['brand_purity']:.3f} | {rr['chance']['body_purity']:.3f} |")
    L += ["", "Figures: gallery.png, deletion.png, stability.png, pca.png, retrieval.png", ""]
    (OUT / "metrics.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
