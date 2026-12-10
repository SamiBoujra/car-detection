"""Online predictor: loads YOLO11s and the ViT once, applies one of the four strategies to new images.

It reuses the evaluation loaders (models.YoloScores, models.load_vit), so preprocessing is identical to
the one the reported results were measured with, and the decision rules of strategies.py, which are
checked against those results by scripts/build_artifacts.py.

For 'adaptive' the ViT is run only on the images the routing rule sends to it, which is where the
latency saving comes from.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..config import ServingConfig
from ..reproducibility import resolve_device, seed_everything, sha256
from .artifacts import Calibration, ClassMap
from .strategies import STRATEGIES, decide

log = logging.getLogger(__name__)


class ModelFilesMissing(RuntimeError):
    pass


class ChecksumMismatch(RuntimeError):
    pass


@dataclass
class Prediction:
    label: str | None                # predicted class name; None = no prediction (strategy 'yolo', no box found)
    index: int                       # class index (0..194), -1 for no prediction
    confidence: float                # calibrated probability of that class (0 for no prediction)
    top_k: list[dict]                # [{"label", "index", "probability"}], best first
    strategy: str
    routed_to_vit: bool | None       # adaptive only: did this image go to the ViT?
    models_run: list[str]
    box: list[float] | None          # YOLO's top box (x1, y1, x2, y2, pixels) when YOLO ran and found one
    timings_ms: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)    # make, body, year, country of the predicted class

    def to_dict(self) -> dict:
        return asdict(self)


class Predictor:
    def __init__(self, cfg: ServingConfig) -> None:
        missing = cfg.missing_files()
        if missing:
            raise ModelFilesMissing("missing model or artifact files: " + ", ".join(missing))
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.classes = ClassMap.load(cfg.artifacts.class_map)
        self.cal = Calibration.load(cfg.artifacts.calibration)
        self.checksums = {"yolo": sha256(cfg.models.yolo_weights), "vit": sha256(cfg.models.vit_run / "best.pt")}
        if cfg.models.verify_checksums:
            expected = {"yolo": self.cal.provenance.get("yolo_weights_sha256"),
                        "vit": self.cal.provenance.get("vit_weights_sha256")}
            bad = [k for k in expected if expected[k] != self.checksums[k]]
            if bad:
                raise ChecksumMismatch(f"weights {bad} differ from those the calibration {self.cal.version} was fitted "
                                       "for; re-fit the calibration or set models.verify_checksums: false")
        t0 = time.perf_counter()
        self._load_models()
        log.info("models loaded", extra={"device": self.device, "seconds": round(time.perf_counter() - t0, 2),
                                         "calibration": self.cal.version})
        if cfg.inference.warmup:
            self.warmup()

    # loading
    def _load_models(self) -> None:
        from ..models import YoloScores, load_vit
        m = self.cfg.models
        names = self.classes.names
        self.yolo = YoloScores(m.yolo_weights, names, imgsz=m.yolo_imgsz, conf=m.yolo_conf, iou=m.yolo_iou,
                               fp16=False, device=self.device)
        self.vit, self.vit_tf, self.vit_kw, self.vit_info = load_vit(m.vit_run, names, self.device)

    def warmup(self, n: int = 2) -> None:
        img = np.full((480, 640, 3), 114, np.uint8)
        for _ in range(n):
            for s in ("yolo", "vit"):
                self.predict(img, strategy=s)
        log.info("warm-up done", extra={"device": self.device})

    def info(self) -> dict:
        return {"device": self.device, "classes": len(self.classes), "calibration_version": self.cal.version,
                "calibration": {k: getattr(self.cal, k) for k in ("t_yolo", "t_vit", "fusion_w", "fusion_t", "adaptive_tau")},
                "verified_test_top1": self.cal.verified_test_top1,
                "weights_sha256": self.checksums, "vit": self.vit_info, "default_strategy": self.cfg.inference.strategy,
                "strategies": list(STRATEGIES)}

    # model calls
    def _run_yolo(self, rgb: np.ndarray) -> tuple[np.ndarray, bool, list[float] | None]:
        r, scores, _ = self.yolo(np.ascontiguousarray(rgb[:, :, ::-1]))     # YoloScores expects BGR
        has_box = len(r.boxes) > 0
        box = r.boxes.xyxy[int(r.boxes.conf.argmax())].tolist() if has_box else None
        return scores.astype(np.float64), has_box, box

    def _run_vit(self, rgb: np.ndarray) -> np.ndarray:
        import torch
        from PIL import Image
        x = self.vit_tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        use_bf16 = self.cfg.models.vit_bf16 and self.device == "cuda"
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=use_bf16):
            z = self.vit(pixel_values=x, **self.vit_kw).logits
        return z.float().cpu().numpy()[0].astype(np.float64)

    def _sync(self) -> None:
        if self.device == "cuda":
            import torch
            torch.cuda.synchronize()

    # public API
    def predict(self, rgb: np.ndarray, strategy: str | None = None, top_k: int | None = None) -> Prediction:
        """rgb: uint8 array (H, W, 3) in RGB order."""
        strategy = strategy or self.cfg.inference.strategy
        top_k = top_k or self.cfg.inference.top_k
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
        if not (isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8):
            raise ValueError("image must be a uint8 array of shape (H, W, 3)")
        t = {}
        start = time.perf_counter()
        scores = valid = box = z = None
        run = []
        if strategy != "vit":
            t0 = time.perf_counter()
            scores, has_box, box = self._run_yolo(rgb)
            self._sync(); t["yolo"] = 1000 * (time.perf_counter() - t0)
            valid, run = np.array([has_box]), ["yolo"]
        if strategy in ("vit", "fusion"):
            t0 = time.perf_counter()
            z = self._run_vit(rgb)[None]
            self._sync(); t["vit"] = 1000 * (time.perf_counter() - t0)
            run.append("vit")
        if strategy == "adaptive":
            from .strategies import needs_vit, yolo_probs
            if needs_vit(yolo_probs(scores[None], valid, self.cal), self.cal)[0]:
                t0 = time.perf_counter()
                z = self._run_vit(rgb)[None]
                self._sync(); t["vit"] = 1000 * (time.perf_counter() - t0)
                run.append("vit")
            else:
                z = np.empty((0, len(self.classes)))
        P, route = decide(strategy, self.cal, scores=None if scores is None else scores[None], valid=valid, vit_logits=z)
        p = P[0]
        order = np.argsort(-p, kind="stable")[:top_k]
        t["total"] = 1000 * (time.perf_counter() - start)
        names = self.classes.names
        if strategy == "yolo" and not valid[0]:          # Phase 1 rule: no box = no prediction
            return Prediction(label=None, index=-1, confidence=0.0, top_k=[], strategy=strategy, routed_to_vit=None,
                              models_run=run, box=None, timings_ms={k: round(v, 2) for k, v in t.items()})
        best = int(order[0])
        meta = {k: self.classes.classes[best].get(k) for k in ("make", "model", "body_coarse", "year", "country")}
        return Prediction(label=names[best], index=best, confidence=float(p[best]),
                          top_k=[{"label": names[i], "index": int(i), "probability": float(p[i])} for i in order],
                          strategy=strategy, routed_to_vit=None if route is None else bool(route[0]),
                          models_run=run, box=box, timings_ms={k: round(v, 2) for k, v in t.items()}, metadata=meta)

    def predict_batch(self, images: list[np.ndarray], strategy: str | None = None, top_k: int | None = None) -> list[Prediction]:
        """Images one after the other (batch 1 per model, the latency-optimal mode measured in Phase 1)."""
        return [self.predict(im, strategy, top_k) for im in images]
