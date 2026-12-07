"""Physical checks of the degradation models: known analytic values, conservation, noise statistics."""

import math

import numpy as np
import pytest

from cardetector.degradations import (DEGRADATIONS, apply, linear_to_srgb, mtf50, psf_box, psf_disk, psf_gaussian,
                                      psf_motion, sensor, snr_mid_grey, srgb_to_linear)


def test_srgb_roundtrip_and_known_values():
    v = np.arange(256, dtype=np.uint8)
    assert (linear_to_srgb(srgb_to_linear(v)) == v).all()
    assert srgb_to_linear(np.array([118], np.uint8))[0] == pytest.approx(0.18, abs=0.003)   # mid grey


def test_psfs_conserve_energy():
    for k in (psf_disk(3), psf_gaussian(2), psf_motion(11, 0.7), psf_box(4)):
        assert k.sum() == pytest.approx(1.0, abs=1e-5)


def test_gaussian_mtf50_matches_analytic():
    # MTF(rho) = exp(-2 pi^2 sigma^2 rho^2)  ->  MTF50 = sqrt(ln 2 / (2 pi^2)) / sigma.
    # The kernel is integrated over each pixel, so its MTF also contains the pixel-aperture factor
    # sinc(u) sinc(v): MTF50 is slightly LOWER than the analytic value for small sigma, equal for large.
    analytic = lambda s: math.sqrt(math.log(2) / (2 * math.pi ** 2)) / s
    for s in (2.0, 3.0, 5.0):
        assert mtf50(psf_gaussian(s)) == pytest.approx(analytic(s), rel=0.01)
    assert mtf50(psf_gaussian(0.5)) < analytic(0.5)


def test_mtf50_decreases_with_blur():
    assert mtf50(psf_disk(1)) > mtf50(psf_disk(3)) > mtf50(psf_disk(8))


def test_shot_noise_is_poisson():
    rng = np.random.default_rng(0)
    lin = np.full((200, 200, 3), 0.18, np.float32)
    out = sensor(lin, 1000, 0.0, rng) * 1000
    assert out.mean() == pytest.approx(180, rel=0.01)
    assert out.var() == pytest.approx(180, rel=0.05)              # variance = mean
    assert snr_mid_grey(1000, 0.0) == pytest.approx(math.sqrt(180))


def test_every_degradation_runs_and_keeps_shape():
    rng = np.random.default_rng(0)
    img = (np.random.default_rng(1).random((120, 200, 3)) * 255).astype(np.uint8)
    other = (np.random.default_rng(2).random((90, 160, 3)) * 255).astype(np.uint8)
    for name, (_, _, levels) in DEGRADATIONS.items():
        out = apply(name, levels[-1], img, rng, box=(40, 20, 160, 100), other=other)
        assert out.shape == img.shape and out.dtype == np.uint8, name
