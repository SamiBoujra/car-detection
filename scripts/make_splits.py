"""Export a COCO-format dataset to the Ultralytics YOLO layout, with a held-out
validation split taken from TRAIN (the test split is never used for tuning).

    python scripts/make_splits.py --dataset stanford_cars --val-frac 0.15 --seed 0

Layout produced (images are hard links: no extra disk space on the same NTFS volume):
    data/<dataset>/yolo/images/{train,val,test}/*.jpg
    data/<dataset>/yolo/labels/{train,val,test}/*.txt     one line: cls cx cy w h (normalised)
    data/<dataset>/yolo/data.yaml
    data/<dataset>/yolo/splits.json                         file lists, for provenance
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from cardetector.params import load_params

ROOT = Path(__file__).resolve().parents[1]


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stratified_split(image_ids: list[int], labels: dict[int, int], frac: float, seed: int) -> set[int]:
    """Pick `frac` of the images of EACH class (at least 1) for validation."""
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for i in image_ids:
        by_class[labels[i]].append(i)
    val = set()
    for cls in sorted(by_class):
        ids = sorted(by_class[cls])
        n = max(1, round(frac * len(ids)))
        val.update(rng.choice(ids, size=n, replace=False).tolist())
    return val


def write_split(coco: dict, ids: list[int], split: str, src_dir: Path, out: Path, cat_to_idx: dict[int, int]) -> None:
    imgs = {im["id"]: im for im in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i in ids:
        im = imgs[i]
        w, h = im["width"], im["height"]
        link(src_dir / im["file_name"], out / "images" / split / im["file_name"])
        lines = []
        for a in anns[i]:
            x, y, bw, bh = a["bbox"]
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            vals = [min(max(v, 0.0), 1.0) for v in (cx, cy, bw / w, bh / h)]
            lines.append(f"{cat_to_idx[a['category_id']]} " + " ".join(f"{v:.6f}" for v in vals))
        (out / "labels" / split / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")


def main() -> None:
    params = load_params("splits")   # params.yaml, section splits
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="stanford_cars")
    p.add_argument("--val-frac", type=float, default=params["val_frac"])
    p.add_argument("--seed", type=int, default=params["seed"])
    a = p.parse_args()

    base = ROOT / "data" / a.dataset
    out = base / "yolo"
    train = json.loads((base / "annotations" / "train.json").read_text(encoding="utf-8"))
    test = json.loads((base / "annotations" / "test.json").read_text(encoding="utf-8"))

    cats = sorted(train["categories"], key=lambda c: c["id"])
    if [c["id"] for c in cats] != sorted(c["id"] for c in test["categories"]):
        raise ValueError("train and test have different categories")
    cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}  # YOLO needs contiguous 0..K-1

    labels = {an["image_id"]: an["category_id"] for an in train["annotations"]}
    all_train = sorted(labels)
    val_ids = stratified_split(all_train, labels, a.val_frac, a.seed)
    train_ids = [i for i in all_train if i not in val_ids]
    test_ids = sorted(im["id"] for im in test["images"])

    write_split(train, train_ids, "train", base / "images" / "train", out, cat_to_idx)
    write_split(train, sorted(val_ids), "val", base / "images" / "train", out, cat_to_idx)
    write_split(test, test_ids, "test", base / "images" / "test", out, cat_to_idx)

    data_yaml = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
                 "names": {i: c["name"] for i, c in enumerate(cats)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    fname = {im["id"]: im["file_name"] for im in train["images"]}
    (out / "splits.json").write_text(json.dumps({
        "seed": a.seed, "val_frac": a.val_frac,
        "train": [fname[i] for i in train_ids], "val": [fname[i] for i in sorted(val_ids)],
    }), encoding="utf-8")
    print(f"train {len(train_ids)} | val {len(val_ids)} | test {len(test_ids)} | classes {len(cats)} -> {out}")


if __name__ == "__main__":
    main()
