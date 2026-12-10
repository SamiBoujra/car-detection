"""Train YOLO11s on Stanford Cars (195 classes): supervised closed-set baseline.

HOW TO RUN: open this file in VS Code and click "Run Python File" (▶ top right).
Training parameters are in params.yaml (section train_yolo); machine settings (workers, run name) in the settings block below.

Results: outputs/train/<RUN_NAME>/
    weights/best.pt   best epoch on the VALIDATION set (use this one)
    results.csv       one row per epoch (losses, val precision/recall/mAP)
    results.png, confusion_matrix.png
    run_info.json     the exact settings + environment (reproducibility)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cardetector.params import load_params

# Settings (edit here)
ROOT = Path(__file__).resolve().parents[1]
params = load_params("train_yolo")   # experiment parameters: params.yaml, section train_yolo

RUN_NAME = "yolo11s_cars"                 # output folder name; use e.g. "smoke" for a test
MODEL = params["model"]                   # COCO-pretrained start point (transfer learning)
DATA = ROOT / "data" / "stanford_cars" / "yolo" / "data.yaml"   # made by make_splits.py
WORKERS = 4               # data-loading processes; set 0 if Windows loader errors (machine setting)
# epochs, patience, imgsz, batch, seed, optimizer, learning rate, augmentation: params.yaml (train_yolo.train_args)
TRAIN_ARGS = {**params["train_args"], "workers": WORKERS}


def main() -> None:
    # Ultralytics prints coloured/Unicode text; force UTF-8 so the Windows console does not crash.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    if not DATA.exists():
        sys.exit(f"Dataset not found: {DATA}\nRun scripts/make_splits.py first.")

    from tqdm import tqdm
    from ultralytics import YOLO

    from cardetector.env import environment_info, setup_logging

    setup_logging()
    project = ROOT / "outputs" / "train"
    model = YOLO(MODEL)

    # Overall progress bar: one step per epoch, showing validation metrics.
    # (Ultralytics still prints its own per-batch bar inside each epoch.)
    bar: dict = {}

    def on_train_start(trainer) -> None:
        bar["pbar"] = tqdm(total=trainer.epochs, desc="epochs", unit="ep", position=0, leave=True)

    def on_fit_epoch_end(trainer) -> None:
        m = trainer.metrics or {}
        bar["pbar"].set_postfix({
            "val_mAP50": f"{m.get('metrics/mAP50(B)', 0):.3f}",
            "val_mAP50-95": f"{m.get('metrics/mAP50-95(B)', 0):.3f}",
            "best_fitness": f"{(trainer.best_fitness or 0):.3f}",
        })
        bar["pbar"].update(1)

    def on_train_end(trainer) -> None:
        if "pbar" in bar:
            bar["pbar"].close()  # may stop early (early stopping): a bar that is not full is expected

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)

    model.train(data=str(DATA), project=str(project), name=RUN_NAME, exist_ok=True, **TRAIN_ARGS)

    run_dir = project / RUN_NAME
    (run_dir / "run_info.json").write_text(json.dumps({
        "run_name": RUN_NAME, "model": MODEL, "data": str(DATA), "train_args": TRAIN_ARGS,
        "environment": environment_info(),
    }, indent=2), encoding="utf-8")
    print(f"Done. Best weights (chosen on validation): {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":  # required on Windows: data-loader workers re-import this module
    main()
