"""Explanation maps and their evaluation (Phase 6). Formulas: docs/phase6_explainability.md.

Images are RGB uint8 arrays at the 640 px working resolution. Every map is returned as a float32
array of the image size (H, W), non-negative, so that all methods and models share one pixel grid.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

GRID = 8          # occlusion / deletion grid (GRID x GRID cells)
GREY = 128
YOLO_PAD = 114    # Ultralytics letterbox colour
HEAD_LAYERS = (16, 19, 22)   # YOLO11 neck outputs read by the Detect head (strides 8, 16, 32)
CAM_LAYER = 10               # last backbone block (C2PSA, stride 32, 512 channels): feeds all three pyramid levels


# shared helpers
def cells(h: int, w: int, g: int = GRID) -> list[tuple[int, int, int, int]]:
    ys, xs = np.linspace(0, h, g + 1).astype(int), np.linspace(0, w, g + 1).astype(int)
    return [(ys[i], ys[i + 1], xs[j], xs[j + 1]) for i in range(g) for j in range(g)]


def grid_pool(m: np.ndarray, g: int = GRID) -> np.ndarray:
    """Mean of the map in each grid cell, flattened (g*g,)."""
    return np.array([m[a:b, c:d].mean() for a, b, c, d in cells(*m.shape, g)])


def grey_cells(img: np.ndarray, idx) -> np.ndarray:
    out = img.copy()
    cs = cells(*img.shape[:2])
    for k in idx:
        a, b, c, d = cs[k]
        out[a:b, c:d] = GREY
    return out


def rank_avg(a: np.ndarray) -> np.ndarray:
    """Ranks 0..n-1 with ties given their average rank (occlusion maps contain many exact zeros)."""
    o = np.argsort(a, kind="stable")
    sa = a[o]
    r = np.empty(len(a))
    start = np.r_[0, np.nonzero(np.diff(sa))[0] + 1]
    end = np.r_[start[1:], len(a)]
    for s0, e0 in zip(start, end):
        r[o[s0:e0]] = (s0 + e0 - 1) / 2
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation with average ranks for ties; nan if either map is constant."""
    ra, rb = rank_avg(np.asarray(a, float)), rank_avg(np.asarray(b, float))
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def top_iou(a: np.ndarray, b: np.ndarray, k: int = 16) -> float:
    A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(A & B) / len(A | B)


def box_share(m: np.ndarray, box) -> tuple[float, float]:
    """(share of the map's mass inside the box, share of the image area covered by the box)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    tot = m.sum()
    inside = m[max(0, y1):y2, max(0, x1):x2].sum()
    return float(inside / tot) if tot > 0 else float("nan"), (y2 - y1) * (x2 - x1) / m.size


def occlusion_map(prob_fn, img: np.ndarray, target: int) -> np.ndarray:
    """Drop of p_target when each grid cell is greyed (clipped at 0), painted back on the image grid."""
    p0 = prob_fn([img])[0, target]
    probs = prob_fn([grey_cells(img, [k]) for k in range(GRID * GRID)])[:, target]
    m = np.zeros(img.shape[:2], np.float32)
    for (a, b, c, d), p in zip(cells(*img.shape[:2]), probs):
        m[a:b, c:d] = max(0.0, p0 - p)
    return m


def deletion_curve(prob_fn, img: np.ndarray, target: int, order, step: int = 4) -> np.ndarray:
    """p_target after greying the first k cells of `order`, k = 0, step, ..., GRID^2."""
    ks = list(range(0, GRID * GRID + 1, step))
    return prob_fn([grey_cells(img, order[:k]) for k in ks])[:, target]


# YOLO
def yolo_input(img: np.ndarray) -> tuple[torch.Tensor, int, int]:
    """Letterbox like Ultralytics predict() for one image (auto=True): pad to a multiple of 32, centred."""
    h, w = img.shape[:2]
    H, W = int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)
    top, left = (H - h) // 2, (W - w) // 2
    canvas = np.full((H, W, 3), YOLO_PAD, np.uint8)
    canvas[top:top + h, left:left + w] = img
    return torch.from_numpy(canvas).permute(2, 0, 1).float().div(255), top, left


class YoloExplainer:
    def __init__(self, weights, temperature: float, device: str = "cuda") -> None:
        from ultralytics import YOLO
        self.m = YOLO(str(weights)).model.float().to(device).eval()
        for p in self.m.parameters():
            p.requires_grad_(True)
        self.T, self.device = temperature, device
        self.feats = {}
        for i in HEAD_LAYERS + (CAM_LAYER,):
            self.m.model[i].register_forward_hook(lambda mod, inp, out, i=i: self.feats.__setitem__(i, out))

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        y = self.m(x)
        return (y[0] if isinstance(y, (tuple, list)) else y)[:, 4:, :]          # (B, C, anchors) sigmoid scores

    @torch.no_grad()
    def scores(self, imgs: list[np.ndarray], batch: int = 32) -> np.ndarray:
        """Class-score vector of the top anchor of every image (same as Phase 1)."""
        out = []
        for i in range(0, len(imgs), batch):
            x = torch.stack([yolo_input(im)[0] for im in imgs[i:i + batch]]).to(self.device)
            s = self._raw(x)
            a = s.max(1).values.argmax(1)
            out.append(s[torch.arange(len(a)), :, a].float().cpu().numpy())
        return np.concatenate(out)

    def probs(self, imgs: list[np.ndarray]) -> np.ndarray:
        from .evaluation import logit, softmax
        return softmax(logit(self.scores(imgs)), self.T)

    def cams(self, img: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
        """Grad-CAM and HiResCAM of the top anchor's class logit, from ONE backward pass at CAM_LAYER.
        Grad-CAM:  ReLU( sum_k mean_ij(g_k) A_k )      (channel weights averaged over the whole map)
        HiResCAM:  ReLU( sum_k g_k * A_k )              (element-wise; Draelos & Carin 2020)"""
        x, top, left = yolo_input(img)
        x = x[None].to(self.device)
        self.feats.clear()
        s = self._raw(x)[0]                                                    # (C, anchors)
        a = int(s.max(0).values.argmax())
        A = self.feats[CAM_LAYER]
        sc = s[target, a].clamp(1e-6, 1 - 1e-6)
        g, = torch.autograd.grad(torch.log(sc) - torch.log1p(-sc), A)         # d logit / dA
        h, w = img.shape[:2]
        out = []
        for m in (g.mean((2, 3), keepdim=True) * A, g * A):
            m = F.relu(m.sum(1, keepdim=True))
            m = F.interpolate(m, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
            out.append(m[top:top + h, left:left + w].detach().float().cpu().numpy())
        return out[0], out[1]


# ViT
class VitExplainer:
    def __init__(self, run_dir, names, temperature: float, device: str = "cuda") -> None:
        from .models import load_vit
        self.model, self.tf, self.kw, info = load_vit(run_dir, names, device, attn_implementation="eager")
        self.T, self.device, self.size = temperature, device, info["img_size"]

    def _x(self, imgs) -> torch.Tensor:
        from PIL import Image
        return torch.stack([self.tf(Image.fromarray(im)) for im in imgs]).to(self.device)

    @torch.no_grad()
    def logits(self, imgs: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.model(pixel_values=self._x(imgs[i:i + batch]), **self.kw).logits.float().cpu().numpy())
        return np.concatenate(out)

    def probs(self, imgs: list[np.ndarray]) -> np.ndarray:
        from .evaluation import softmax
        return softmax(self.logits(imgs), self.T)

    def _to_image(self, m: torch.Tensor, shape) -> np.ndarray:
        """Patch or pixel map on the 384 x 384 input -> image grid (the ViT squashed the image to a square)."""
        return F.interpolate(m[None, None].float(), size=shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    @torch.no_grad()
    def rollout(self, img: np.ndarray) -> np.ndarray:
        att = self.model(pixel_values=self._x([img]), output_attentions=True, **self.kw).attentions
        n = att[0].shape[-1]
        R = torch.eye(n, device=self.device)
        for A in att:
            A = 0.5 * A[0].mean(0) + 0.5 * torch.eye(n, device=self.device)
            R = (A / A.sum(-1, keepdim=True)) @ R
        g = self.size // 16
        return self._to_image(R[0, 1:].reshape(g, g), img.shape[:2])

    def gradient_attention(self, img: np.ndarray, target: int) -> np.ndarray:
        """Gradient-weighted attention relevance (Chefer, Gur & Wolf, ICCV 2021).
        For each layer: A_bar = mean over heads of ReLU(dz_target/dA * A); R <- R + A_bar R, from R = I.
        The [CLS] row of R over the patches is class-specific, unlike plain attention rollout."""
        out = self.model(pixel_values=self._x([img]), output_attentions=True, **self.kw)
        att = out.attentions
        grads = torch.autograd.grad(out.logits[0, target], att)
        n = att[0].shape[-1]
        R = torch.eye(n, device=self.device)
        for A, G in zip(att, grads):
            Ab = (G[0] * A[0]).clamp(min=0).mean(0)
            R = R + Ab @ R
        g = self.size // 16
        return self._to_image(R[0, 1:].detach().reshape(g, g), img.shape[:2])

    def integrated_gradients(self, img: np.ndarray, target: int, steps: int = 16, batch: int = 8) -> tuple[np.ndarray, float]:
        """Integrated gradients from a grey baseline. Kept for reference only: on this ViT the completeness
        error did not converge at an affordable number of steps (see docs/phase6_explainability.md)."""
        x = self._x([img])
        x0 = torch.zeros_like(x)                                   # grey image after normalisation
        total = torch.zeros_like(x)
        alphas = (torch.arange(steps, device=self.device) + 0.5) / steps
        for i in range(0, steps, batch):
            a = alphas[i:i + batch, None, None, None]
            xi = (x0 + a * (x - x0)).requires_grad_(True)
            z = self.model(pixel_values=xi, **self.kw).logits[:, target].sum()
            g, = torch.autograd.grad(z, xi)
            total += g.sum(0, keepdim=True)
        ig = (x - x0) * total / steps
        with torch.no_grad():
            f1 = self.model(pixel_values=x, **self.kw).logits[0, target]
            f0 = self.model(pixel_values=x0, **self.kw).logits[0, target]
        err = float(abs(ig.sum() - (f1 - f0)) / (abs(f1 - f0) + 1e-6))
        return self._to_image(ig[0].abs().sum(0), img.shape[:2]), err
