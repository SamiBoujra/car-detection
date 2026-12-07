"""Load the trained models for evaluation, with the same preprocessing as in training/evaluation.

* load_vit:   the fine-tuned ViT from outputs/vit/<run>/ (best.pt + test_metrics.json)
* YoloScores: the fine-tuned YOLO11s, returning the usual predict() result AND the full class-score
              vector of its highest-scoring box, read from the detection head before NMS.

Why the score vector: after NMS, Ultralytics keeps one class and one score per box. A classifier-like
top-k for YOLO must rank classes for the SAME box, not count different boxes as different hypotheses.
The head outputs, for every anchor a, a box and a vector s_a in [0,1]^C of independent sigmoid scores.
The top box of predict() is the anchor a* = argmax_a max_c s_a[c] (NMS always keeps the highest box),
so s_a* is that box's score for every class.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def class_names(annotation_file: Path) -> list[str]:
    """Vocabulary shared by YOLO and the ViT: category names sorted by category id."""
    cats = json.loads(Path(annotation_file).read_text(encoding="utf-8"))["categories"]
    return [c["name"] for c in sorted(cats, key=lambda c: c["id"])]


def load_vit(run_dir: Path, names: list[str], device: str = "cuda", attn_implementation: str | None = None):
    """Returns (model, transform, forward_kwargs, settings). Eval preprocessing = train_vit.py eval_tf."""
    os.environ["USE_HUB_KERNELS"] = "NO"   # transformers 5.x queries the Hub on train()/eval() otherwise
    import torch
    from torchvision import transforms as T
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

    run_dir = Path(run_dir)
    info = json.loads((run_dir / "test_metrics.json").read_text())
    model_id, size = info["model"], info["img_size"]
    cfg = AutoConfig.from_pretrained(model_id, id2label=dict(enumerate(names)),
                                     label2id={n: i for i, n in enumerate(names)})
    # attn_implementation="eager" is needed to return attention maps (Phase 6); default = fastest available
    model = AutoModelForImageClassification.from_config(cfg, **({"attn_implementation": attn_implementation} if attn_implementation else {}))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    proc = AutoImageProcessor.from_pretrained(model_id)
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(proc.image_mean, proc.image_std)])
    kwargs = {"interpolate_pos_encoding": True} if cfg.model_type == "vit" and size != 224 else {}
    return model, tf, kwargs, {"run": run_dir.name, "model": model_id, "img_size": size}


class YoloScores:
    """YOLO predict() + class-score vector of the top box (pre-NMS head output)."""

    def __init__(self, weights: Path, names: list[str], imgsz: int = 640, conf: float = 0.001,
                 iou: float = 0.7, max_det: int = 300, fp16: bool = False, device: str = "cuda") -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        yolo_names = [self.model.names[i] for i in range(len(self.model.names))]
        if yolo_names != names:
            raise ValueError("YOLO class order differs from the dataset vocabulary")
        self.args = dict(imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device, verbose=False,
                         quantize="fp16" if fp16 else "fp32")
        self._raw = None
        self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), **self.args)   # builds the predictor
        head = self.model.predictor.model.model.model[-1]                         # Detect module actually run
        head.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output) -> None:
        y = output[0] if isinstance(output, (tuple, list)) else output           # (B, 4 + C, anchors)
        self._raw = y.detach()

    def __call__(self, bgr: np.ndarray):
        """bgr: uint8 (H, W, 3), OpenCV channel order. Returns (Results, top-box class scores (C,), agrees)
        where `agrees` checks that the pre-NMS top anchor gives the class and score of predict()'s top box."""
        r = self.model.predict(bgr, **self.args)[0]
        s = self._raw[0, 4:, :].float()                       # (C, anchors), sigmoid scores
        a = int(s.max(0).values.argmax())
        vec = s[:, a].cpu().numpy()
        if len(r.boxes):
            top = int(r.boxes.conf.argmax())
            agrees = int(r.boxes.cls[top]) == int(vec.argmax()) and abs(float(r.boxes.conf[top]) - float(vec.max())) < 1e-3
        else:
            agrees = float(vec.max()) < self.args["conf"]
        return r, vec, agrees

    def settings(self) -> dict:
        return {"weights": str(self.model.ckpt_path), **{k: v for k, v in self.args.items() if k != "verbose"}}
