"""Fine-tune a Vision Transformer (ViT) as a car-model CLASSIFIER on Stanford Cars (195 classes).

HOW TO RUN: open this file in VS Code and click "Run Python File" (top right).
Training parameters are in params.yaml (section train_vit); machine settings (workers, run name, smoke test) in the settings block below.

Difference with YOLO: a classifier outputs ONE label per image (no box). Stanford Cars has one car
per image, so we can compare it with YOLO's top-1 accuracy (92.45 % on test).
Same train/val split as the YOLO run (data/stanford_cars/yolo/splits.json): fair comparison.
The test set is used ONCE, at the end, with the best epoch chosen on validation.

Results: outputs/vit/<RUN_NAME>/
    best.pt             weights of the best epoch (validation top-1)
    history.csv         one row per epoch (train loss, val top-1/top-5, lr, epoch time, peak GPU memory)
                        note: with MixUp/CutMix the train loss is higher by design (mixed targets);
                        compare runs on val_top1, not on train_loss
    test_metrics.json   final test top-1 / top-5 / brand accuracy / speed + settings
    test_predictions.csv  one row per test image (true, predicted, top-5, confidence)
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from pathlib import Path

from cardetector.params import load_params  # noqa: E402

# Settings (edit here)  (experiment parameters: params.yaml, section train_vit)
params = load_params("train_vit")
ROOT = Path(__file__).resolve().parents[1]

RUN_NAME = "vit_b16_384_improved"     # output folder name (first run, 224 px, is in vit_b16_cars)
MODEL_ID = params["model_id"]   # ViT-B/16 fine-tuned at 384 px: position embeddings already 24x24
# Other options (same code works): "google/vit-base-patch16-224", "facebook/dinov2-base" (86 M)

IMG_SIZE = params["img_size"]         # 24x24 = 576 patches (224 px gave 196): ~3x more detail on grilles and badges
CROP = params["crop"]          # "full" = whole image (fair vs YOLO, which must find the car itself)
                       # "box"  = crop the ground-truth box (+10 % margin): an UPPER BOUND, since at
                       #          test time it uses the true box, which a real system does not have
EPOCHS = params["epochs"]            # was 20: stronger regularisation (below) makes learning slower
BATCH = params["batch"]             # 384 px needs ~3x the memory of 224; 16 per step...
ACCUM_STEPS = params["accum_steps"]        # ...x 2 accumulated steps = effective batch 32, as in the first run
LR = params["lr"]              # learning rate of the LAST transformer block (AdamW)
LAYER_DECAY = params["layer_decay"]     # layer-wise LR decay: each block below gets 0.75x the LR of the one above
                       # (block 1 gets ~0.03x): protects general pretrained features. 1.0 = off
HEAD_LR_MULT = params["head_lr_mult"]      # the new 195-class head learns 10x faster than the last block (it starts random)
WEIGHT_DECAY = params["weight_decay"]    # not applied to biases, LayerNorms, position embeddings and [CLS]
WARMUP_EPOCHS = params["warmup_epochs"]      # then cosine decay to 0
LABEL_SMOOTHING = params["label_smoothing"]
DROP_PATH = params["drop_path"]        # stochastic depth: randomly skip a block's branches, up to 10 % for the last block. 0 = off
RANDAUGMENT = params["randaugment"]     # 2 random image operations per training image (rotate, shear, contrast...)
MIX_PROB = params["mix_prob"]         # share of training batches mixed with MixUp or CutMix (half each). 0 = off
WORKERS = 4            # set 0 if Windows data-loader errors
SEED = params["seed"]
MAX_STEPS = None       # e.g. 20 for a quick smoke test (steps per epoch); None = full epochs
DATA = ROOT / "data" / "stanford_cars"
OUT = ROOT / "outputs" / "vit" / RUN_NAME


# dataset (top-level class: required for Windows multi-process loading)
class CarsDataset:
    def __init__(self, items, transform):
        self.items = items            # list of (path, label_index, bbox_xywh or None)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        path, label, box = self.items[i]
        img = Image.open(path).convert("RGB")
        if box is not None:
            x, y, w, h = box
            mx, my = 0.1 * w, 0.1 * h
            img = img.crop((max(0, x - mx), max(0, y - my),
                            min(img.width, x + w + mx), min(img.height, y + h + my)))
        return self.transform(img), label


def load_split(json_name: str, image_dir: Path, cat_to_idx: dict, keep: set | None):
    coco = json.loads((DATA / "annotations" / json_name).read_text(encoding="utf-8"))
    ann = {a["image_id"]: a for a in coco["annotations"]}
    items = []
    for im in coco["images"]:
        if keep is not None and im["file_name"] not in keep:
            continue
        a = ann[im["id"]]
        box = a["bbox"] if CROP == "box" else None
        items.append((str(image_dir / im["file_name"]), cat_to_idx[a["category_id"]], box))
    return items, coco


def evaluate(model, loader, device, kwargs, desc):
    import torch
    from tqdm import tqdm
    model.eval()
    all_logits, all_labels = [], []
    for x, y in tqdm(loader, desc=desc, leave=False):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=x.to(device, non_blocking=True), **kwargs).logits
        all_logits.append(logits.float().cpu())
        all_labels.append(y)
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    top5 = logits.topk(5, dim=1).indices
    return {"top1": (top5[:, 0] == labels).float().mean().item(),
            "top5": (top5 == labels[:, None]).any(1).float().mean().item()}, logits, labels


def add_stochastic_depth(model, max_rate: float) -> None:
    """Stochastic depth (drop path) for Hugging Face ViT layers, which do not implement it.

    During training, each block's attention branch and MLP branch are dropped independently per
    image with probability p_i (0 for the first block, rising linearly to max_rate for the last);
    kept branches are scaled by 1/(1-p_i) so the expected output is unchanged. At eval: no effect.
    """
    import types

    import torch

    # the block list moved between transformers versions (vit.encoder.layer -> vit.layers): find it
    n_cfg = model.config.num_hidden_layers
    layers = next(m for m in model.modules()
                  if isinstance(m, torch.nn.ModuleList) and len(m) == n_cfg and hasattr(m[0], "attention"))
    n = len(layers)

    def drop(x, p, training):
        if not training or p == 0.0:
            return x
        keep = torch.empty((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device, dtype=x.dtype).bernoulli_(1 - p)
        return x * keep / (1 - p)

    def forward(self, hidden_states, attention_mask=None, **kwargs):  # same maths as ViTLayer.forward
        a, _ = self.attention(self.layernorm_before(hidden_states), attention_mask, **kwargs)
        hidden_states = hidden_states + drop(self.dropout(a), self.drop_rate, self.training)
        m = self.mlp(self.layernorm_after(hidden_states))
        return hidden_states + drop(self.dropout(m), self.drop_rate, self.training)

    for i, layer in enumerate(layers):
        layer.drop_rate = max_rate * i / max(1, n - 1)
        layer.forward = types.MethodType(forward, layer)


def param_groups(model, n_layers: int):
    """AdamW groups with layer-wise LR decay and no weight decay on norms/biases/embeddings."""
    import re
    groups: dict = {}
    for name, p in model.named_parameters():
        if name.startswith("classifier"):
            depth, scale = n_layers + 1, HEAD_LR_MULT
        else:
            m = re.search(r"\.layers?\.(\d+)\.", name)       # "vit.layers.3." or "encoder.layer.3."
            depth = int(m.group(1)) + 1 if m else (0 if "embeddings" in name else n_layers + 1)
            scale = LAYER_DECAY ** max(0, n_layers - depth)    # last block & final norm: 1.0, embeddings: 0.75^12
        no_wd = p.ndim <= 1 or any(k in name for k in ("position_embeddings", "cls_token", "mask_token"))
        key = (depth, scale, no_wd)
        g = groups.setdefault(key, {"params": [], "lr": LR * scale, "weight_decay": 0.0 if no_wd else WEIGHT_DECAY})
        g["params"].append(p)
    return list(groups.values())


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    import os
    # transformers >= 5 enables "Hub kernels" by default: every model.train()/model.eval() switch
    # queries huggingface.co, which got rate-limited (HTTP 429) and crashed a run at epoch 5.
    # The kernel never loaded on this GPU anyway, so turn the feature off (must be set before import).
    os.environ["USE_HUB_KERNELS"] = "NO"

    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms as T
    from tqdm import tqdm
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    from cardetector.env import environment_info, setup_logging

    setup_logging()
    import logging
    # transformers' optional "kernels" package logs one INFO line per forward pass: keep warnings only.
    logging.getLogger().setLevel(logging.WARNING)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)

    # data
    test_coco = json.loads((DATA / "annotations" / "test.json").read_text(encoding="utf-8"))
    cats = sorted(test_coco["categories"], key=lambda c: c["id"])
    cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}          # 195 classes -> 0..194
    splits = json.loads((DATA / "yolo" / "splits.json").read_text())
    train_items, _ = load_split("train.json", DATA / "images" / "train", cat_to_idx, set(splits["train"]))
    val_items, _ = load_split("train.json", DATA / "images" / "train", cat_to_idx, set(splits["val"]))
    test_items, _ = load_split("test.json", DATA / "images" / "test", cat_to_idx, None)
    print(f"train {len(train_items)}  val {len(val_items)}  test {len(test_items)}  classes {len(cats)}")

    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    norm = T.Normalize(proc.image_mean, proc.image_std)
    # Cars are wide: squash to a square instead of center-cropping (a crop would cut the car).
    train_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)),
                          T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
                          T.RandomHorizontalFlip(),
                          # RandAugment already includes colour/contrast/brightness changes
                          T.RandAugment(num_ops=2, magnitude=9) if RANDAUGMENT else T.ColorJitter(0.2, 0.2, 0.2),
                          T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), norm])

    dl = dict(batch_size=BATCH, num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
    train_loader = DataLoader(CarsDataset(train_items, train_tf), shuffle=True, drop_last=True, **dl)
    val_loader = DataLoader(CarsDataset(val_items, eval_tf), shuffle=False, **dl)
    test_loader = DataLoader(CarsDataset(test_items, eval_tf), shuffle=False, **dl)

    # model: pretrained ViT, new 195-class head
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_ID, ignore_mismatched_sizes=True, use_kernels=False,   # num_labels comes from id2label
        id2label={i: c["name"] for i, c in enumerate(cats)},
        label2id={c["name"]: i for i, c in enumerate(cats)}).to(device)
    # Plain ViT has fixed position embeddings for 224; interpolate them for other sizes.
    fwd_kwargs = {"interpolate_pos_encoding": True} if model.config.model_type == "vit" and IMG_SIZE != 224 else {}
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_ID}: {n_params / 1e6:.1f} M parameters")

    if DROP_PATH > 0:
        if model.config.model_type == "vit":
            add_stochastic_depth(model, DROP_PATH)
        else:
            print(f"DROP_PATH ignored: only implemented for plain ViT (this is {model.config.model_type})")

    opt = torch.optim.AdamW(param_groups(model, model.config.num_hidden_layers))
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    # one optimizer update every ACCUM_STEPS batches
    steps_per_epoch = min(len(train_loader), MAX_STEPS or 10**9)
    updates_per_epoch = max(1, steps_per_epoch // ACCUM_STEPS)
    total, warm = EPOCHS * updates_per_epoch, WARMUP_EPOCHS * updates_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)   # accepts hard or soft (mixed) labels

    from torchvision.transforms import v2
    mixers = [v2.MixUp(alpha=0.8, num_classes=len(cats)), v2.CutMix(alpha=1.0, num_classes=len(cats))]

    # training
    best_top1, history = -1.0, []
    t_start = time.time()
    epoch_bar = tqdm(range(1, EPOCHS + 1), desc="epochs", unit="ep", position=0)
    for epoch in epoch_bar:
        t_epoch = time.time()
        model.train()
        running, seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}", leave=False, position=1,
                                           total=steps_per_epoch)):
            if step >= updates_per_epoch * ACCUM_STEPS:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if random.random() < MIX_PROB:
                x, y = random.choice(mixers)(x, y)        # y becomes soft labels (e.g. 0.7 Audi / 0.3 BMW)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(pixel_values=x, **fwd_kwargs).logits.float(), y)
            (loss / ACCUM_STEPS).backward()
            if (step + 1) % ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                opt.zero_grad(set_to_none=True)
            running += loss.item() * len(x); seen += len(x)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9

        val, _, _ = evaluate(model, val_loader, device, fwd_kwargs, "val")
        row = {"epoch": epoch, "train_loss": running / seen, "val_top1": val["top1"], "val_top5": val["top5"],
               "lr_last_block": max(g["lr"] for g in opt.param_groups if g["base_lr"] <= LR),
               "epoch_seconds": round(time.time() - t_epoch, 1), "peak_gpu_gb": round(peak_gb, 2)}
        history.append(row)
        if val["top1"] > best_top1:
            best_top1 = val["top1"]
            torch.save(model.state_dict(), OUT / "best.pt")
        epoch_bar.set_postfix(loss=f"{row['train_loss']:.3f}", val_top1=f"{val['top1']:.4f}",
                              best=f"{best_top1:.4f}")
        with open(OUT / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(history)
    train_hours = (time.time() - t_start) / 3600

    # final test (once, best epoch)
    model.load_state_dict(torch.load(OUT / "best.pt", map_location=device))
    test, logits, labels = evaluate(model, test_loader, device, fwd_kwargs, "test")
    probs = logits.softmax(1)
    top5 = probs.topk(5, dim=1)
    make = [c["make"] for c in cats]
    pred = top5.indices[:, 0]
    brand_acc = float(np.mean([make[p] == make[t] for p, t in zip(pred.tolist(), labels.tolist())]))

    # speed: batch 1, like the YOLO timing (warm-up first, GPU synchronised)
    model.eval()
    x1 = next(iter(test_loader))[0][:1].to(device)
    times = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(60):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            model(pixel_values=x1, **fwd_kwargs)
            torch.cuda.synchronize()
            if i >= 10:
                times.append((time.perf_counter() - t0) * 1000)

    result = {"model": MODEL_ID, "crop": CROP, "img_size": IMG_SIZE, "params_M": n_params / 1e6,
              "best_val_top1": best_top1, "test_top1": test["top1"], "test_top5": test["top5"],
              "test_brand_accuracy": brand_acc, "ms_per_image_batch1_median": float(np.median(times)),
              "train_hours": train_hours, "num_test_images": len(labels),
              "settings": {k: v for k, v in globals().items() if k.isupper() and k not in ("ROOT", "DATA", "OUT")},
              "environment": environment_info()}
    (OUT / "test_metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    with open(OUT / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "confidence", "correct", "top5"])
        for (path, _, _), t, idx, p in zip(test_items, labels.tolist(), top5.indices.tolist(), top5.values.tolist()):
            w.writerow([Path(path).name, cats[t]["name"], cats[idx[0]]["name"], f"{p[0]:.4f}",
                        idx[0] == t, " | ".join(cats[j]["name"] for j in idx)])

    print(f"\nTEST  top-1 {test['top1']:.2%}   top-5 {test['top5']:.2%}   brand {brand_acc:.2%}   "
          f"{result['ms_per_image_batch1_median']:.1f} ms/img")
    print("YOLO11s_cars for reference: top-1 92.45 %, top-5 93.9 %, brand 96.9 %, 11.6 ms/img (includes box finding)")
    print(f"Saved to {OUT}")


if __name__ == "__main__":  # required on Windows: data-loader workers re-import this module
    main()
