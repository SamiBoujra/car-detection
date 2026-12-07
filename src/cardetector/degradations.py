"""Physically motivated image degradations (Phase 5). Formulas: docs/phase5_robustness.md.

Images are RGB uint8 arrays (H, W, 3) at the working resolution. Optical, sensor, white-balance and
haze operations run in linear RGB (float32, [0, 1]); JPEG and resampling act on encoded sRGB.
Every function takes the severity parameter value and a numpy Generator (for random choices).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

WORK_LONG_SIDE = 640
GREY = 128


# colour encoding
def srgb_to_linear(img_u8: np.ndarray) -> np.ndarray:
    v = img_u8.astype(np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    l = np.clip(lin, 0.0, 1.0)
    v = np.where(l <= 0.0031308, 12.92 * l, 1.055 * np.power(l, 1 / 2.4) - 0.055)
    return np.clip(np.round(v * 255.0), 0, 255).astype(np.uint8)


def to_working_resolution(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize so that the long side is WORK_LONG_SIDE. Returns (image, scale factor)."""
    h, w = img.shape[:2]
    s = WORK_LONG_SIDE / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp), s


# point spread functions (normalised to sum 1)
def _supersampled(fn, radius: float, ss: int = 8) -> np.ndarray:
    n = 2 * int(math.ceil(radius)) + 1
    c = (np.arange(n * ss) + 0.5) / ss - n / 2
    X, Y = np.meshgrid(c, c)
    k = fn(X, Y).reshape(n, ss, n, ss).mean((1, 3))
    return (k / k.sum()).astype(np.float32)


def psf_disk(radius: float) -> np.ndarray:
    """Pillbox (geometric defocus), anti-aliased by 8x8 supersampling of each pixel."""
    return _supersampled(lambda x, y: (x * x + y * y <= radius * radius).astype(float), radius + 1)


def psf_gaussian(sigma: float) -> np.ndarray:
    return _supersampled(lambda x, y: np.exp(-(x * x + y * y) / (2 * sigma * sigma)), 3 * sigma + 1, ss=4)


def psf_motion(length: float, angle_rad: float) -> np.ndarray:
    """Uniform line segment of `length` px (constant-velocity motion during the exposure)."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)

    def seg(x, y):
        along, across = x * c + y * s, -x * s + y * c
        return ((np.abs(along) <= length / 2) & (np.abs(across) <= 0.5)).astype(float)
    return _supersampled(seg, length / 2 + 1)


def psf_box(f: int) -> np.ndarray:
    """Pixel aperture of an f-times larger pixel (used for the MTF of the resolution experiment)."""
    return np.full((f, f), 1.0 / (f * f), np.float32)


def convolve(lin: np.ndarray, psf: np.ndarray) -> np.ndarray:
    return cv2.filter2D(lin, -1, psf, borderType=cv2.BORDER_REFLECT_101)


def mtf_radial(psf: np.ndarray, n: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthally averaged |OTF| of a PSF. Returns (frequency in cycles/px, MTF), up to Nyquist."""
    pad = np.zeros((n, n), np.float64)
    pad[:psf.shape[0], :psf.shape[1]] = psf
    H = np.abs(np.fft.fftshift(np.fft.fft2(pad)))
    f = np.fft.fftshift(np.fft.fftfreq(n))
    FX, FY = np.meshgrid(f, f)
    r = np.hypot(FX, FY)
    bins = np.linspace(0, 0.5, 257)
    idx = np.digitize(r.ravel(), bins) - 1
    ok = (idx >= 0) & (idx < 256)
    mtf = np.bincount(idx[ok], weights=H.ravel()[ok], minlength=256) / np.maximum(np.bincount(idx[ok], minlength=256), 1)
    return (bins[:-1] + bins[1:]) / 2, mtf / mtf[0]


def mtf50(psf: np.ndarray) -> float:
    """First frequency (cycles/px) where the radial MTF falls to 0.5 (linear interpolation); 0.5 if never."""
    f, m = mtf_radial(psf)
    below = np.nonzero(m < 0.5)[0]
    if len(below) == 0:
        return 0.5
    i = below[0]
    return float(f[i - 1] + (m[i - 1] - 0.5) * (f[i] - f[i - 1]) / (m[i - 1] - m[i]))


# sensor
def sensor(lin: np.ndarray, n_max: float, read_e: float, rng: np.random.Generator, poisson: bool = True) -> np.ndarray:
    """Photo-electrons ~ Poisson(N_max L) + N(0, read_e^2), clipped at the full well, back to [0, 1]."""
    s = lin.astype(np.float64) * n_max
    e = rng.poisson(s).astype(np.float64) if poisson else s
    if read_e > 0:
        e = e + rng.normal(0.0, read_e, e.shape)
    return np.clip(e / n_max, 0, 1).astype(np.float32)


def snr_mid_grey(n_max: float, read_e: float, poisson: bool = True) -> float:
    s = 0.18 * n_max
    return s / math.sqrt((s if poisson else 0.0) + read_e ** 2)


# the degradations: name -> (family, physical parameter, severities)
DEGRADATIONS: dict[str, tuple[str, str, list]] = {
    "defocus": ("optical", "PSF radius R (px)", [1, 2, 3, 5, 8]),
    "gaussian_psf": ("optical", "PSF sigma (px)", [0.5, 1, 2, 3, 5]),
    "motion_blur": ("optical", "blur length (px)", [3, 7, 11, 17, 25]),
    "resolution": ("optical", "pixel size factor f", [2, 3, 4, 6, 8]),
    "chromatic_aberration": ("optical", "lateral CA delta (%)", [0.2, 0.4, 0.6, 0.8, 1.2]),
    "vignetting": ("optical", "corner illumination", [0.8, 0.6, 0.45, 0.3, 0.2]),
    "shot_noise": ("sensor", "full well N_max (e-)", [2000, 500, 150, 50, 20]),
    "read_noise": ("sensor", "read noise (e-), N_max = 10000", [20, 50, 100, 200, 400]),
    "low_light": ("sensor", "N_max (e-), read noise 3 e-", [400, 150, 60, 25, 10]),
    "overexposure": ("sensor", "exposure (+EV)", [0.5, 1, 1.5, 2, 3]),
    "underexposure": ("sensor", "exposure (-EV)", [1, 2, 3, 4, 5]),
    "adc_bits": ("sensor", "ADC bits (linear)", [8, 6, 5, 4, 3]),
    "jpeg": ("digital", "JPEG quality", [50, 30, 15, 8, 4]),
    "nearest_resampling": ("digital", "factor f", [2, 3, 4, 6, 8]),
    "color_shift": ("digital", "white balance error (stops)", [0.15, 0.3, 0.5, 0.7, 1.0]),
    "haze": ("digital", "1 - transmission", [0.15, 0.3, 0.45, 0.6, 0.75]),
    "occlusion": ("scene", "occluded share of the car box", [0.1, 0.2, 0.3, 0.45, 0.6]),
    "background": ("scene", "foreign background weight", [0.2, 0.4, 0.6, 0.8, 1.0]),
    "scale": ("scene", "scale factor", [0.8, 0.65, 0.5, 0.4, 0.3]),
}

READ_NOISE_NMAX, LOW_LIGHT_READ = 10000, 3.0


def physical_quality(name: str, p: float) -> dict:
    """MTF50 (cycles/px) for blur-type degradations, mid-grey SNR (dB) for noise ones."""
    if name == "defocus":
        return {"mtf50": mtf50(psf_disk(p))}
    if name == "gaussian_psf":
        return {"mtf50": mtf50(psf_gaussian(p))}
    if name == "motion_blur":
        return {"mtf50": mtf50(psf_motion(p, 0.0))}          # azimuthal average: independent of the angle
    if name == "resolution":
        return {"mtf50": mtf50(psf_box(int(p)))}
    if name == "shot_noise":
        return {"snr_db": 20 * math.log10(snr_mid_grey(p, 0.0))}
    if name == "read_noise":
        return {"snr_db": 20 * math.log10(snr_mid_grey(READ_NOISE_NMAX, p, poisson=False))}
    if name == "low_light":
        return {"snr_db": 20 * math.log10(snr_mid_grey(p, LOW_LIGHT_READ))}
    return {}


def _scale_channel(ch: np.ndarray, k: float) -> np.ndarray:
    h, w = ch.shape
    M = np.array([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * h / 2]], np.float32)
    return cv2.warpAffine(ch, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply(name: str, p: float, img: np.ndarray, rng: np.random.Generator, box=None, other: np.ndarray | None = None) -> np.ndarray:
    """Degrade one working-resolution RGB uint8 image. box = true car box (x1, y1, x2, y2) in working
    pixels (occlusion, background); other = another working image (background)."""
    h, w = img.shape[:2]
    if name in ("defocus", "gaussian_psf", "motion_blur"):
        psf = {"defocus": lambda: psf_disk(p), "gaussian_psf": lambda: psf_gaussian(p),
               "motion_blur": lambda: psf_motion(p, rng.uniform(0, math.pi))}[name]()
        return linear_to_srgb(convolve(srgb_to_linear(img), psf))
    if name == "resolution":
        lin = srgb_to_linear(img)
        small = cv2.resize(lin, (max(1, round(w / p)), max(1, round(h / p))), interpolation=cv2.INTER_AREA)
        return linear_to_srgb(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))
    if name == "chromatic_aberration":
        lin = srgb_to_linear(img)
        d = p / 100
        lin = np.stack([_scale_channel(lin[..., 0], 1 + d), lin[..., 1], _scale_channel(lin[..., 2], 1 - d)], -1)
        return linear_to_srgb(lin)
    if name == "vignetting":
        inv_f2 = p ** -0.5 - 1                                # (1 + 1/f^2)^-2 = c at the corner
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        return linear_to_srgb(srgb_to_linear(img) * ((1 + r2 * inv_f2) ** -2)[..., None])
    if name == "shot_noise":
        return linear_to_srgb(sensor(srgb_to_linear(img), p, 0.0, rng))
    if name == "read_noise":
        return linear_to_srgb(sensor(srgb_to_linear(img), READ_NOISE_NMAX, p, rng, poisson=False))
    if name == "low_light":
        return linear_to_srgb(sensor(srgb_to_linear(img), p, LOW_LIGHT_READ, rng))
    if name == "overexposure":
        return linear_to_srgb(srgb_to_linear(img) * 2 ** p)
    if name == "underexposure":
        return linear_to_srgb(srgb_to_linear(img) * 2 ** -p)
    if name == "adc_bits":
        q = 2 ** int(p) - 1
        return linear_to_srgb(np.round(srgb_to_linear(img) * q) / q)
    if name == "jpeg":
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(p)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()
    if name == "nearest_resampling":
        small = cv2.resize(img, (max(1, round(w / p)), max(1, round(h / p))), interpolation=cv2.INTER_NEAREST)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if name == "color_shift":
        return linear_to_srgb(srgb_to_linear(img) * np.array([2 ** p, 1.0, 2 ** -p], np.float32))
    if name == "haze":
        return linear_to_srgb((1 - p) * srgb_to_linear(img) + p * 0.8)
    if name == "occlusion":
        out = img.copy()
        x1, y1, x2, y2 = box
        bw, bh = (x2 - x1) * math.sqrt(p), (y2 - y1) * math.sqrt(p)
        ox, oy = rng.uniform(x1, max(x1, x2 - bw)), rng.uniform(y1, max(y1, y2 - bh))
        out[int(oy):int(round(oy + bh)), int(ox):int(round(ox + bw))] = GREY
        return out
    if name == "background":
        x1, y1, x2, y2 = box
        mx, my = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
        mask = np.ones((h, w), bool)
        mask[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)] = False
        bg = cv2.resize(other, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        out = img.astype(np.float32)
        out[mask] = (1 - p) * out[mask] + p * bg[mask]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    if name == "scale":
        sw, sh = max(1, round(w * p)), max(1, round(h * p))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        top, left = (h - sh) // 2, (w - sw) // 2
        fill = [int(v) for v in img.reshape(-1, 3).mean(0)]          # uniform surround: no extra structure
        return cv2.copyMakeBorder(small, top, h - sh - top, left, w - sw - left, cv2.BORDER_CONSTANT, value=fill)
    raise ValueError(name)
