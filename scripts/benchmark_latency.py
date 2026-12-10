"""Controlled latency / throughput benchmark of YOLO11s and the ViT, same protocol for both (Phase 1).

HOW TO RUN: click "Run Python File" in VS Code. ~10 min. Plug the laptop in, close other GPU programs,
and use the same Windows power mode for every run you want to compare.

Protocol
  * The same N_IMAGES random test images for both models; JPEG bytes are read into RAM first, so disk
    speed is excluded and decoding is included.
  * WARMUP iterations before timing every configuration (GPU clocks, cuDNN autotuning, memory pools).
  * Every stage is bracketed by torch.cuda.synchronize(): CUDA kernels are asynchronous, without it
    the time measured is the kernel launch, not the computation.
  * Batch 1, per image:
      decode  JPEG bytes -> array (OpenCV for YOLO, PIL for the ViT: the same as in evaluation)
      pre     YOLO: letterbox to 640 + to tensor + to GPU;  ViT: resize to a square + normalise + to GPU
      fwd     network forward pass
      post    YOLO: NMS + boxes back to image coordinates;  ViT: softmax + top-5 + copy to CPU
      e2e     wall time from bytes to final prediction (includes Python overhead between stages)
    YOLO stage times come from Ultralytics' own profiler (it also synchronises CUDA).
  * Throughput: forward pass only, on an already preprocessed batch, for BATCH_SIZES. YOLO uses a fixed
    640 x 640 input here (in batch-1 predict() the letterbox keeps the aspect ratio, e.g. 640 x 448,
    so this slightly overestimates YOLO's batched cost).
  * Peak GPU memory: torch.cuda.max_memory_allocated() during each configuration (memory allocated by
    PyTorch tensors; the CUDA context itself, ~300-500 MB, is not included).
  * Precisions: fp32 for both, fp16 for both (YOLO: half weights; ViT: fp16 autocast), plus the ViT in
    bf16 autocast, the setting used in training and evaluation.

Output: results/phase1/latency.json and latency.md
"""

from __future__ import annotations

import io
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from cardetector.params import load_params  # noqa: E402

# Settings  (experiment parameters: params.yaml, section benchmark_latency)
params = load_params("benchmark_latency")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
YOLO_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
N_IMAGES = params["n_images"]
WARMUP = params["warmup"]
BATCH_SIZES = params["batch_sizes"]
THROUGHPUT_ITERS = params["throughput_iters"]
SEED = params["seed"]
OUT = ROOT / "results" / "phase1"


def gpu_state() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu,pstate",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:   # noqa: BLE001 - informative only
        return f"unavailable ({e})"


def stats(x) -> dict:
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "sd": float(x.std()), "n": len(x)}


def bench_yolo(jpegs: list[bytes], precision: str) -> dict:
    import cv2
    import torch
    from tqdm import tqdm
    from ultralytics import YOLO

    model = YOLO(str(YOLO_WEIGHTS))
    args = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, device="cuda", verbose=False, quantize=precision)
    decode = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    for b in jpegs[:WARMUP]:
        model.predict(decode(b), **args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for b in tqdm(jpegs, desc=f"YOLO {precision}", mininterval=2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = decode(b)
        t1 = time.perf_counter()
        r = model.predict(img, **args)[0]
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        rows.append(((t1 - t0) * 1e3, r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"], (t2 - t0) * 1e3))
    res = {k: stats(v) for k, v in zip(("decode", "pre", "fwd", "post", "e2e"), zip(*rows))}
    res["peak_memory_mb_batch1"] = torch.cuda.max_memory_allocated() / 2**20

    net = model.predictor.model                      # AutoBackend: casts the input to the model's dtype
    res["throughput"] = {}
    for bs in BATCH_SIZES:
        x = torch.rand(bs, 3, 640, 640, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(10):
                net(x.half() if net.fp16 else x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(THROUGHPUT_ITERS):
                net(x.half() if net.fp16 else x)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / THROUGHPUT_ITERS
        res["throughput"][bs] = {"images_per_s": bs / dt, "ms_per_batch": dt * 1e3,
                                 "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20}
    del model, net
    torch.cuda.empty_cache()
    return res


def bench_vit(jpegs: list[bytes], precision: str, names: list[str]) -> dict:
    import torch
    from PIL import Image
    from tqdm import tqdm

    from cardetector.models import load_vit

    model, tf, kw, info = load_vit(VIT_RUN, names)
    dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    amp = lambda: torch.autocast("cuda", dtype=dtype, enabled=dtype is not None)

    def run(b: bytes):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(b)).convert("RGB")
        t1 = time.perf_counter()
        x = tf(img).unsqueeze(0).to("cuda")
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        with torch.no_grad(), amp():
            z = model(pixel_values=x, **kw).logits
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        top = z.float().softmax(-1).topk(5)
        _ = top.indices.cpu(), top.values.cpu()
        t4 = time.perf_counter()
        return [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3, (t4 - t0) * 1e3]

    for b in jpegs[:WARMUP]:
        run(b)
    torch.cuda.reset_peak_memory_stats()
    rows = [run(b) for b in tqdm(jpegs, desc=f"ViT {precision}", mininterval=2)]
    res = {k: stats(v) for k, v in zip(("decode", "pre", "fwd", "post", "e2e"), zip(*rows))}
    res["peak_memory_mb_batch1"] = torch.cuda.max_memory_allocated() / 2**20
    res["throughput"] = {}
    S = info["img_size"]
    for bs in BATCH_SIZES:
        x = torch.rand(bs, 3, S, S, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), amp():
            for _ in range(10):
                model(pixel_values=x, **kw)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(THROUGHPUT_ITERS):
                model(pixel_values=x, **kw)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / THROUGHPUT_ITERS
        res["throughput"][bs] = {"images_per_s": bs / dt, "ms_per_batch": dt * 1e3,
                                 "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20}
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    import torch

    from cardetector.env import environment_info
    from cardetector.models import class_names

    torch.backends.cudnn.benchmark = False
    names = class_names(DATA / "annotations" / "test.json")
    files = sorted((DATA / "images" / "test").glob("*.jpg"))
    rng = np.random.default_rng(SEED)
    chosen = [files[i] for i in sorted(rng.choice(len(files), N_IMAGES, replace=False))]
    jpegs = [p.read_bytes() for p in chosen]

    report = {"protocol": __doc__.split("Output:")[0].strip(), "images": [p.name for p in chosen],
              "environment": environment_info(), "gpu_state_start": gpu_state(), "results": {}}
    for model, precision in [("YOLO11s", "fp32"), ("YOLO11s", "fp16"),
                             ("ViT-B/16 384", "fp32"), ("ViT-B/16 384", "fp16"), ("ViT-B/16 384", "bf16")]:
        r = bench_yolo(jpegs, precision) if model == "YOLO11s" else bench_vit(jpegs, precision, names)
        r["gpu_state_after"] = gpu_state()
        report["results"][f"{model} {precision}"] = r
    (OUT / "latency.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "latency.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    L = ["# Latency benchmark\n", f"{N_IMAGES} test images, batch 1, {WARMUP} warm-up images. "
         f"GPU: {report['environment'].get('gpu')}. GPU state at start (SM clock, max clock, power, temp, P-state): "
         f"{report['gpu_state_start']}\n", "## Batch 1 (ms): median / P95 / SD\n",
         "| model | precision | decode | pre | forward | post | end-to-end | peak GPU memory (MB) |", "|---|---|---|---|---|---|---|---:|"]
    f = lambda s: f"{s['median']:.2f} / {s['p95']:.2f} / {s['sd']:.2f}"
    for k, r in report["results"].items():
        m, p = k.rsplit(" ", 1)
        L.append(f"| {m} | {p} | {f(r['decode'])} | {f(r['pre'])} | {f(r['fwd'])} | {f(r['post'])} | {f(r['e2e'])} | "
                 f"{r['peak_memory_mb_batch1']:.0f} |")
    L += ["\n## Forward-pass throughput (images / s; peak memory MB)\n",
          "| model | precision | " + " | ".join(f"batch {b}" for b in BATCH_SIZES) + " |", "|---|---|" + "---:|" * len(BATCH_SIZES)]
    for k, r in report["results"].items():
        m, p = k.rsplit(" ", 1)
        L.append(f"| {m} | {p} | " + " | ".join(f"{t['images_per_s']:.0f} ({t['peak_memory_mb']:.0f})"
                                               for t in r["throughput"].values()) + " |")
    L.append("\nGPU state after each configuration: see latency.json (a falling SM clock means thermal or power throttling).")
    (OUT / "latency.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
