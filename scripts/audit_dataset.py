"""Phase 0 audit of the prepared Stanford Cars data (read-only: nothing is modified).

Run: python scripts/audit_dataset.py
Writes: results/audit/dataset_audit.json and results/audit/near_duplicates.csv

Checks
  1. counts, classes and missing classes vs the official 196-class release
  2. class balance per split (train / val / test)
  3. train/val split: disjoint, stratified, reproducible from splits.json
  4. exact duplicates (MD5 of the file bytes) and near-duplicates (64-bit difference hash,
     Hamming distance <= DHASH_MAX) within and across splits
  5. bounding boxes: inside the image, positive area, YOLO label files consistent with COCO
  6. class index consistency between YOLO (data.yaml / label files) and the ViT (sorted category ids)
  7. image properties: size distribution, grayscale images
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section audit)
params = load_params("audit")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
OUT = ROOT / "results" / "audit"
OFFICIAL = {"classes": 196, "train": 8144, "test": 8041}   # Krause et al., 2013
DHASH_MAX = params["dhash_max"]          # Hamming distance (out of 64 bits) counted as a near-duplicate
BOX_TOL = params["box_tol"]          # pixels of tolerance for boxes touching the border


def dhash(path: Path) -> int:
    """Difference hash: 9x8 grayscale thumbnail, 1 bit per horizontal gradient sign."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    coco = {s: json.loads((DATA / "annotations" / f"{s}.json").read_text(encoding="utf-8")) for s in ("train", "test")}
    splits = json.loads((DATA / "yolo" / "splits.json").read_text())
    info = json.loads((DATA / "tanganke_info.json").read_text(encoding="utf-8"))
    official_names = info["dataset_info"]["default"]["features"]["label"]["names"]

    # 1. counts and classes
    cats = {c["id"]: c for c in coco["test"]["categories"]}
    names = {c["name"] for c in cats.values()}
    report["counts"] = {
        "classes": len(cats), "official_classes": OFFICIAL["classes"],
        "missing_classes": [n for n in official_names if n not in names],
        "train_images": len(coco["train"]["images"]), "official_train": OFFICIAL["train"],
        "test_images": len(coco["test"]["images"]), "official_test": OFFICIAL["test"],
        "train_val_split": {"train": len(splits["train"]), "val": len(splits["val"]),
                            "seed": splits.get("seed"), "val_frac": splits.get("val_frac")},
        "same_categories_train_test": coco["train"]["categories"] == coco["test"]["categories"],
    }

    # 2. class balance
    file_label = {}
    for s in ("train", "test"):
        f_of = {im["id"]: im["file_name"] for im in coco[s]["images"]}
        for a in coco[s]["annotations"]:
            file_label[(s, f_of[a["image_id"]])] = a["category_id"]
    groups = {"train": [("train", f) for f in splits["train"]], "val": [("train", f) for f in splits["val"]],
              "test": [k for k in file_label if k[0] == "test"]}
    balance = {}
    for g, keys in groups.items():
        cnt = Counter(file_label[k] for k in keys)
        v = np.array([cnt.get(c, 0) for c in cats])
        balance[g] = {"min": int(v.min()), "max": int(v.max()), "mean": round(float(v.mean()), 2),
                      "classes_with_0": int((v == 0).sum()),
                      "min_class": cats[min(cats, key=lambda c: cnt.get(c, 0))]["name"],
                      "max_class": cats[max(cats, key=lambda c: cnt.get(c, 0))]["name"]}
    tr, va = Counter(file_label[k] for k in groups["train"]), Counter(file_label[k] for k in groups["val"])
    fr = np.array([va[c] / (va[c] + tr[c]) for c in cats])
    balance["val_fraction_per_class"] = {"min": round(float(fr.min()), 3), "max": round(float(fr.max()), 3)}
    report["class_balance"] = balance

    # 3. split separation
    report["split_separation"] = {
        "train_val_overlap": len(set(splits["train"]) & set(splits["val"])),
        "train_plus_val_equals_train_json": sorted(splits["train"] + splits["val"]) ==
                                             sorted(im["file_name"] for im in coco["train"]["images"]),
        "same_file_name_in_train_and_test": len({im["file_name"] for im in coco["train"]["images"]} &
                                                {im["file_name"] for im in coco["test"]["images"]}),
        "note": "train and test reuse the same file names (00001.jpg...) for different images",
    }

    # 4. duplicates
    items = []   # (group, file, path)
    for g, keys in groups.items():
        for s, f in keys:
            items.append((g, f, DATA / "images" / s / f))
    md5s, hashes = {}, {}
    for g, f, p in tqdm(items, desc="hashing", mininterval=2):
        md5s[(g, f)] = md5(p)
        hashes[(g, f)] = dhash(p)
    by_md5 = defaultdict(list)
    for k, h in md5s.items():
        by_md5[h].append(k)
    exact = [v for v in by_md5.values() if len(v) > 1]
    exact_pairs = Counter("-".join(sorted({a[0], b[0]})) for v in exact for a, b in combinations(v, 2))

    keys = list(hashes)
    H = np.array([hashes[k] for k in keys], dtype=np.uint64)
    near = []
    for i in tqdm(range(len(keys)), desc="near-duplicates", mininterval=2):
        x = np.bitwise_xor(H[i + 1:], H[i])
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for j in np.nonzero(d <= DHASH_MAX)[0]:
            a, b = keys[i], keys[i + 1 + j]
            near.append((a[0], a[1], b[0], b[1], int(d[j]), md5s[a] == md5s[b],
                         cats[file_label[("test" if a[0] == "test" else "train", a[1])]]["name"],
                         cats[file_label[("test" if b[0] == "test" else "train", b[1])]]["name"]))
    with open(OUT / "near_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split_a", "file_a", "split_b", "file_b", "hamming", "identical_bytes", "label_a", "label_b"])
        w.writerows(near)
    near_pairs = Counter("-".join(sorted({n[0], n[2]})) for n in near)
    report["duplicates"] = {
        "exact_groups": len(exact), "exact_pairs_by_splits": dict(exact_pairs),
        "near_pairs_by_splits": dict(near_pairs), "near_threshold_bits": DHASH_MAX,
        "near_pairs_with_different_labels": sum(n[6] != n[7] for n in near),
        "note": "near-duplicate pairs must be checked visually: dHash also matches different photos with similar layout",
    }

    # 5. boxes
    bad = Counter()
    rel_area = []
    for s in ("train", "test"):
        size = {im["id"]: (im["width"], im["height"]) for im in coco[s]["images"]}
        for a in coco[s]["annotations"]:
            x, y, w, h = a["bbox"]
            W, H_ = size[a["image_id"]]
            if w <= 0 or h <= 0:
                bad["non_positive_size"] += 1
            if x < -BOX_TOL or y < -BOX_TOL or x + w > W + BOX_TOL or y + h > H_ + BOX_TOL:
                bad["outside_image"] += 1
            rel_area.append(w * h / (W * H_))
        bad[f"{s}_boxes_per_image_not_1"] = sum(v != 1 for v in Counter(a["image_id"] for a in coco[s]["annotations"]).values())
    ra = np.array(rel_area)
    report["boxes"] = {**bad, "relative_area": {"min": round(float(ra.min()), 3), "p05": round(float(np.percentile(ra, 5)), 3),
                                                "median": round(float(np.median(ra)), 3), "max": round(float(ra.max()), 3)}}

    # 6. label consistency YOLO vs ViT
    data_yaml = yaml.safe_load((DATA / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    yolo_names = [data_yaml["names"][i] for i in range(len(data_yaml["names"]))]
    vit_names = [cats[c]["name"] for c in sorted(cats)]          # train_vit.py: categories sorted by id
    mism = 0
    for g, keys_ in groups.items():
        for s, f in keys_:
            lines = (DATA / "yolo" / "labels" / g / (Path(f).stem + ".txt")).read_text().split()
            if yolo_names[int(lines[0])] != cats[file_label[(s, f)]]["name"]:
                mism += 1
    report["label_consistency"] = {"yolo_names_equal_vit_order": yolo_names == vit_names,
                                   "yolo_label_files_with_wrong_class": mism}

    # 7. image properties
    props = Counter()
    sizes = []
    for s in ("train", "test"):
        for im in coco[s]["images"]:
            props[im.get("mode", "?")] += 1
            sizes.append(min(im["width"], im["height"]))
    sz = np.array(sizes)
    report["images"] = {"modes": dict(props), "short_side": {"min": int(sz.min()), "p05": int(np.percentile(sz, 5)),
                                                             "median": int(np.median(sz)), "max": int(sz.max())}}

    (OUT / "dataset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
