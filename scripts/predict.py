"""Predict the car model in one or more images with the production Predictor; prints JSON lines.

HOW TO RUN: click "Run Python File" in VS Code (uses the example images below), or
    python scripts/predict.py path/to/car.jpg [more.jpg ...] --strategy adaptive --top-k 5
Configuration: configs/serving.yaml (override with --config or CARDET__ environment variables).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from cardetector.config import load_config
from cardetector.env import setup_logging
from cardetector.serving.predictor import Predictor

# Settings (used when no argument is given)
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [ROOT / "data" / "stanford_cars" / "images" / "test" / f for f in ("00001.jpg", "00087.jpg", "01234.jpg")]


def read_rgb(path: Path) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))
    except (FileNotFoundError, UnidentifiedImageError) as e:
        raise SystemExit(f"cannot read image {path}: {e}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="*", type=Path, default=EXAMPLES)
    ap.add_argument("--strategy", choices=["yolo", "vit", "fusion", "adaptive"])
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args(argv)
    overrides = {"device": a.device} if a.device else {}
    cfg = load_config(a.config, overrides=overrides)
    setup_logging(cfg.logging.level, json_format=cfg.logging.json_format)
    log = logging.getLogger("predict")
    predictor = Predictor(cfg)
    for path in a.images:
        p = predictor.predict(read_rgb(path), strategy=a.strategy, top_k=a.top_k)
        log.info("prediction", extra={"image": str(path), "label": p.label, "confidence": round(p.confidence, 4),
                                      "strategy": p.strategy, "routed_to_vit": p.routed_to_vit, "ms": p.timings_ms["total"]})
        sys.stdout.write(json.dumps({"image": path.name, **p.to_dict()}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
