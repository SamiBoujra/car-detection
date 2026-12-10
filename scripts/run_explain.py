"""Phase 6: explanation maps, deletion tests, stability under degradation, YOLO embeddings (GPU, ~45 min).

HOW TO RUN: click "Run Python File" in VS Code. Methods: docs/phase6_explainability.md.
The maps are skipped if outputs/phase6/explain.npz exists, the embeddings if their files exist.

Output: outputs/phase6/explain.npz       maps (64 x 64 and 8 x 8), predictions, deletion curves, stability maps
        outputs/phase6/yolo_embed_<split>.npz   512-d YOLO embeddings of every train / test image
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section run_explain)
params = load_params("run_explain")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
PRED = ROOT / "outputs" / "predictions"
YOLO_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
PHASE2 = ROOT / "results" / "phase2" / "metrics.json"
OUT = ROOT / "outputs" / "phase6"
N_ERRORS = params["n_errors"]                 # per model
RANDOM_ORDERS = params["random_orders"]             # random deletion orders (baseline)
STABILITY = params["stability"]     # Phase 5 degradations and parameter values
MAP_SIZE = params["map_size"]                 # stored map resolution (maps are also pooled to the 8 x 8 grid)
SEED = params["seed"]
LIMIT = None                  # e.g. 6 for a quick check (writes to outputs/phase6_check/)
METHODS = ["yolo_gradcam", "yolo_hirescam", "yolo_occlusion", "vit_rollout", "vit_gradattn", "vit_occlusion"]


def select() -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Random set (1 per class) + error sets of YOLO and ViT; clean test images only."""
    from cardetector.duplicates import duplicated_test_files
    y = np.load(PRED / "yolo11s_cars" / "test.npz")
    v = np.load(PRED / "vit_b16_384_improved" / "test.npz")
    dup = duplicated_test_files(ROOT / "results" / "audit" / "near_duplicates.csv")
    ok = np.array([f not in dup for f in y["files"]])
    rng = np.random.default_rng(SEED)
    idx, kind = [], []
    for c in np.unique(y["labels"]):
        pool = np.nonzero((y["labels"] == c) & ok)[0]
        idx.append(int(rng.choice(pool))); kind.append("random")
    for name, wrong in (("yolo_error", y["scores"].argmax(1) != y["labels"]), ("vit_error", v["logits"].argmax(1) != v["labels"])):
        pool = [i for i in np.nonzero(wrong & ok)[0] if i not in idx]
        for i in rng.choice(pool, min(N_ERRORS, len(pool)), replace=False):
            idx.append(int(i)); kind.append(name)
    if LIMIT:
        keep = list(range(LIMIT // 2)) + list(range(len(idx) - LIMIT // 2, len(idx)))
        idx, kind = [idx[k] for k in keep], [kind[k] for k in keep]
    x, yy, w, h = y["gt_box"][idx].T
    return [str(f) for f in y["files"][idx]], y["labels"][idx], np.stack([x, yy, x + w, yy + h], 1), kind


def small(m: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.resize(m.astype(np.float32), (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA).astype(np.float16)


def all_maps(img, yolo, vit, ty, tv):
    from cardetector.explain import occlusion_map
    m = dict(zip(["yolo_gradcam", "yolo_hirescam"], yolo.cams(img, ty)))
    m["yolo_occlusion"] = occlusion_map(yolo.probs, img, ty)
    m["vit_rollout"] = vit.rollout(img)
    m["vit_gradattn"] = vit.gradient_attention(img, tv)
    m["vit_occlusion"] = occlusion_map(vit.probs, img, tv)
    return m


def embeddings(yolo, split: str, out: Path) -> None:
    """Global average of YOLO's stride-32 neck output (layer 22) for every image of a split."""
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from PIL import Image
    from tqdm import tqdm

    from cardetector.degradations import to_working_resolution
    from cardetector.explain import yolo_input
    d = np.load(PRED / "yolo11s_cars" / f"{'train' if split == 'train' else split}.npz") if split != "train" else None
    if split == "train":
        d = np.load(PRED / "vit_b16_384_improved" / "train.npz")            # same file order as the ViT features
    folder = DATA / "images" / ("test" if split == "test" else "train")
    load = lambda f: to_working_resolution(np.asarray(Image.open(folder / f).convert("RGB")))[0]
    feats = []
    with ThreadPoolExecutor(4) as pool, torch.no_grad():
        for img in tqdm(pool.map(load, d["files"]), total=len(d["files"]), desc=f"YOLO embeddings {split}", mininterval=5):
            yolo.feats.clear()
            yolo.m(yolo_input(img)[0][None].to("cuda"))
            feats.append(yolo.feats[22].mean((2, 3))[0].float().cpu().numpy())
    np.savez_compressed(out, features=np.stack(feats).astype(np.float16), files=d["files"], labels=d["labels"])


def main() -> None:
    from PIL import Image
    from tqdm import tqdm

    from cardetector.degradations import DEGRADATIONS, apply, to_working_resolution
    from cardetector.explain import GRID, YoloExplainer, VitExplainer, deletion_curve, grid_pool
    from cardetector.models import class_names

    root = OUT if LIMIT is None else ROOT / "outputs" / "phase6_check"
    root.mkdir(parents=True, exist_ok=True)
    T = json.loads(PHASE2.read_text())["temperatures_val"]
    names = class_names(DATA / "annotations" / "test.json")
    yolo = YoloExplainer(YOLO_WEIGHTS, T["A"])
    out = root / "explain.npz"
    if not out.exists():
        vit = VitExplainer(VIT_RUN, names, T["B"])
        files, labels, boxes, kind = select()
        rng = np.random.default_rng(SEED)
        rec = {k: [] for k in ["yolo_pred", "vit_pred", "box", "shape"] + [f"map_{m}" for m in METHODS]
               + [f"grid_{m}" for m in METHODS] + [f"del_{m}" for m in METHODS] + ["del_yolo_random", "del_vit_random"]}
        stab = {f"{d}_{k}": [] for d in STABILITY for k in ["yolo_pred", "vit_pred"] + [f"grid_{m}" for m in METHODS]}
        for i, f in enumerate(tqdm(files, desc="maps", mininterval=5)):
            img, s = to_working_resolution(np.asarray(Image.open(DATA / "images" / "test" / f).convert("RGB")))
            ty, tv = int(yolo.scores([img])[0].argmax()), int(vit.logits([img])[0].argmax())
            maps = all_maps(img, yolo, vit, ty, tv)
            rec["yolo_pred"].append(ty); rec["vit_pred"].append(tv); rec["box"].append(boxes[i] * s); rec["shape"].append(img.shape[:2])
            for m, mp in maps.items():
                rec[f"map_{m}"].append(small(mp))
                g = grid_pool(mp)
                rec[f"grid_{m}"].append(g)
                fn, t = (yolo.probs, ty) if m.startswith("yolo") else (vit.probs, tv)
                rec[f"del_{m}"].append(deletion_curve(fn, img, t, np.argsort(-g)))
            for who, fn, t in (("yolo", yolo.probs, ty), ("vit", vit.probs, tv)):
                rec[f"del_{who}_random"].append(np.mean([deletion_curve(fn, img, t, rng.permutation(GRID * GRID))
                                                         for _ in range(RANDOM_ORDERS)], 0))
            if kind[i] == "random":                       # stability under degradation
                for d, p in STABILITY.items():
                    cid = list(DEGRADATIONS).index(d) + 1
                    dimg = apply(d, p, img, np.random.default_rng([SEED, cid, i]), box=boxes[i] * s)
                    dy, dv = int(yolo.scores([dimg])[0].argmax()), int(vit.logits([dimg])[0].argmax())
                    dm = all_maps(dimg, yolo, vit, ty, tv)  # same target classes as on the clean image
                    stab[f"{d}_yolo_pred"].append(dy); stab[f"{d}_vit_pred"].append(dv)
                    for m, mp in dm.items():
                        stab[f"{d}_grid_{m}"].append(grid_pool(mp))
        np.savez_compressed(out, files=np.array(files), labels=labels, kind=np.array(kind),
                            **{k: np.array(v) for k, v in rec.items()}, **{f"stab_{k}": np.array(v) for k, v in stab.items()},
                            settings=json.dumps({"random_orders": RANDOM_ORDERS, "stability": STABILITY,
                                                 "grid": GRID, "seed": SEED}))
        del vit
    if LIMIT is None:
        for split in ("train", "test"):
            f = root / f"yolo_embed_{split}.npz"
            if not f.exists():
                embeddings(yolo, split, f)
    print(f"done: {root.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
