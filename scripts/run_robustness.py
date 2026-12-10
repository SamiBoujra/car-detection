"""Phase 5: run YOLO and the ViT on degraded test images (GPU, ~1-1.5 h).

HOW TO RUN: click "Run Python File" in VS Code. Degradation models and protocol: docs/phase5_robustness.md.
Conditions already computed are skipped, so the run can be stopped and restarted.

Images: N_PER_CLASS test images per class (seed 0, duplicated photos excluded), resized to a 640 px long side.
Every model sees exactly the same degraded pixels (seeded per condition and image).

Output: outputs/phase5/<degradation>_<severity 1-5>.npz and clean_0.npz
        yolo_scores (N, C) class scores of the top box, n_boxes, n_boxes_025, vit_logits (N, C), labels, files
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section run_robustness)
params = load_params("run_robustness")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
PRED = ROOT / "outputs" / "predictions"
YOLO_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
OUT = ROOT / "outputs" / "phase5"
N_PER_CLASS = params["n_per_class"]
SEED = params["seed"]
BATCH = 32
WORKERS = 6            # set 0 if Windows data-loader errors
ONLY = None            # e.g. ["defocus", "jpeg"] to run a subset of degradations


def select_images() -> tuple[list[str], np.ndarray, np.ndarray]:
    """N_PER_CLASS clean test images per class: (files, labels, true boxes x1y1x2y2 in original pixels)."""
    from cardetector.duplicates import duplicated_test_files
    d = np.load(PRED / "yolo11s_cars" / "test.npz")
    dup = duplicated_test_files(ROOT / "results" / "audit" / "near_duplicates.csv")
    rng = np.random.default_rng(SEED)
    idx = []
    for c in np.unique(d["labels"]):
        pool = [i for i in np.nonzero(d["labels"] == c)[0] if d["files"][i] not in dup]
        idx += sorted(rng.choice(pool, min(N_PER_CLASS, len(pool)), replace=False).tolist())
    x, y, w, h = d["gt_box"][idx].T
    return [str(f) for f in d["files"][idx]], d["labels"][idx], np.stack([x, y, x + w, y + h], 1)


class DegradedImages:   # top-level class: required for Windows multi-process loading
    def __init__(self, files, boxes, conditions, transform):
        self.files, self.boxes, self.conditions, self.tf = files, boxes, conditions, transform

    def __len__(self):
        return len(self.conditions) * len(self.files)

    def _load(self, i):
        from PIL import Image

        from cardetector.degradations import to_working_resolution
        img = np.asarray(Image.open(DATA / "images" / "test" / self.files[i]).convert("RGB"))
        return to_working_resolution(img)

    def __getitem__(self, k):
        from PIL import Image

        from cardetector.degradations import apply
        c, i = divmod(k, len(self.files))
        cid, name, level = self.conditions[c]
        img, s = self._load(i)
        if name != "clean":
            other = self._load((i + len(self.files) // 2) % len(self.files))[0] if name == "background" else None
            rng = np.random.default_rng([SEED, cid, i])
            img = apply(name, level, img, rng, box=self.boxes[i] * s, other=other)
        return img, self.tf(Image.fromarray(img))


def collate(batch):
    import torch
    return [b[0] for b in batch], torch.stack([b[1] for b in batch])


def main() -> None:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from cardetector.degradations import DEGRADATIONS
    from cardetector.models import YoloScores, class_names, load_vit

    OUT.mkdir(parents=True, exist_ok=True)
    files, labels, boxes = select_images()
    n = len(files)
    conds = [(0, "clean", 0)]
    for cid, (name, (_, _, levels)) in enumerate(DEGRADATIONS.items(), start=1):
        if ONLY is None or name in ONLY:
            conds += [(cid * 10 + s, name, lv) for s, lv in enumerate(levels, start=1)]
    out_of = lambda c: OUT / f"{c[1]}_{(c[0] % 10) if c[1] != 'clean' else 0}.npz"
    todo = [c for c in conds if not out_of(c).exists()]
    print(f"{n} images, {len(conds)} conditions, {len(todo)} to run")
    if not todo:
        return

    names = class_names(DATA / "annotations" / "test.json")
    vit, tf, kw, _ = load_vit(VIT_RUN, names)
    yolo = YoloScores(YOLO_WEIGHTS, names)
    ds = DegradedImages(files, boxes, todo, tf)
    # one batch never mixes two conditions; batches come in condition order
    batches = [list(range(c * n + b, c * n + min(b + BATCH, n))) for c in range(len(todo)) for b in range(0, n, BATCH)]
    dl = DataLoader(ds, batch_sampler=batches, num_workers=WORKERS, collate_fn=collate, persistent_workers=WORKERS > 0)
    buf = {"ys": [], "nb": [], "nb25": [], "vz": []}
    done = 0
    for imgs, x in tqdm(dl, total=len(batches), desc="conditions x batches", mininterval=5):
        for im in imgs:
            r, vec, _ = yolo(np.ascontiguousarray(im[..., ::-1]))
            conf = r.boxes.conf.cpu().numpy()
            buf["ys"].append(vec.astype(np.float16)); buf["nb"].append(len(conf)); buf["nb25"].append(int((conf >= 0.25).sum()))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            buf["vz"].append(vit(pixel_values=x.to("cuda", non_blocking=True), **kw).logits.float().cpu().numpy())
        if len(buf["ys"]) == n:                                   # condition complete
            c = todo[done]
            np.savez_compressed(out_of(c), yolo_scores=np.stack(buf["ys"]), n_boxes=np.array(buf["nb"]),
                                n_boxes_025=np.array(buf["nb25"]), vit_logits=np.concatenate(buf["vz"]).astype(np.float16),
                                labels=labels, files=np.array(files),
                                condition=json.dumps({"name": c[1], "severity": c[0] % 10 if c[1] != "clean" else 0, "parameter": c[2]}))
            buf = {k: [] for k in buf}
            done += 1
    print(f"done: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
