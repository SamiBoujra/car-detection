"""Online Predictor vs the stored offline predictions on real test images (needs GPU, weights, data).

Run with:  pytest -m gpu tests/test_serving_gpu.py
"""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "predictions"
IMAGES = ROOT / "data" / "stanford_cars" / "images" / "test"
N = 200

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def predictor():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    from cardetector.config import load_config
    from cardetector.serving.predictor import ModelFilesMissing, Predictor
    try:
        return Predictor(load_config(overrides={"device": "cuda", "inference": {"warmup": True}}))
    except ModelFilesMissing as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def stored():
    if not (PRED / "yolo11s_cars" / "test.npz").exists() or not IMAGES.exists():
        pytest.skip("stored predictions or test images missing")
    y, v = np.load(PRED / "yolo11s_cars" / "test.npz"), np.load(PRED / "vit_b16_384_improved" / "test.npz")
    idx = np.random.default_rng(0).choice(len(y["files"]), N, replace=False)
    return y, v, idx


@pytest.mark.parametrize("strategy", ["yolo", "vit", "fusion", "adaptive"])
def test_online_matches_offline(predictor, stored, strategy):
    from PIL import Image

    from cardetector.serving import decide
    y, v, idx = stored
    P, route = decide(strategy, predictor.cal, scores=y["scores"][idx].astype(np.float64), valid=y["n_boxes"][idx] > 0,
                      vit_logits=v["logits"][idx].astype(np.float64))
    same, routed_same = 0, 0
    for k, i in enumerate(idx):
        rgb = np.asarray(Image.open(IMAGES / y["files"][i]).convert("RGB"))
        p = predictor.predict(rgb, strategy=strategy)
        same += p.index == int(P[k].argmax()) or (p.label is None and y["n_boxes"][i] == 0)
        if route is not None:
            routed_same += p.routed_to_vit == bool(route[k])
    # identical code and weights; differences can only come from JPEG decoding (OpenCV vs PIL in the export)
    # and bf16 non-determinism, which flip at most a few borderline images
    assert same / N >= 0.98, f"{strategy}: only {same}/{N} identical decisions"
    if route is not None:
        assert routed_same / N >= 0.98
    print(f"\n{strategy}: {same}/{N} identical decisions" + (f", routing identical on {routed_same}/{N}" if route is not None else ""))
