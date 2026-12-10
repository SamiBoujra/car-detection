"""Seeds, device selection and file fingerprints."""

from __future__ import annotations

import hashlib
import logging
import os
import random
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Python, NumPy and PyTorch (CPU and CUDA) seeds. deterministic=True also asks cuDNN / PyTorch for
    deterministic kernels, which is slower and only matters for training, not for inference."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(device: str) -> str:
    """'auto' -> 'cuda' if a GPU is usable, else 'cpu'. Asking for 'cuda' without a GPU is an error."""
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but no CUDA GPU is available (use 'auto' or 'cpu')")
    return device


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit(path: str | Path | None = None) -> str | None:
    """Last commit touching `path` (or HEAD); None outside a git checkout."""
    cmd = ["git", "log", "-1", "--format=%H"] + (["--", str(path)] if path else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                             cwd=Path(__file__).resolve().parents[2]).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None
