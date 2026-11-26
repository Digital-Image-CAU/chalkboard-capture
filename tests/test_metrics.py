"""Tests for the evaluation metrics. OpenCV is used as a reference implementation only."""

import cv2
import numpy as np
import pytest

from chalkboard_capture.eval import metrics

RNG = np.random.default_rng(0)
R = metrics.SSIM_RADIUS


def _board(h: int = 60, w: int = 80) -> np.ndarray:
    """Smooth gradient with a few bright strokes, float32 in [0, 1]."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = 0.2 + 0.3 * xx / w + 0.1 * yy / h
    img[20:23, 10:60] = 0.9
    img[35:50, 40:43] = 0.9
    return img.astype(np.float32)


def _ssim_opencv(a: np.ndarray, b: np.ndarray) -> float:
    """Reference SSIM from the OpenCV tutorial (11 x 11 Gaussian, sigma 1.5), border cropped."""
    a, b = a.astype(np.float64), b.astype(np.float64)

    def blur(x):
        return cv2.GaussianBlur(x, (2 * R + 1, 2 * R + 1), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(s[R:-R, R:-R].mean())


def test_psnr():
    a = np.zeros((10, 10), np.float32)
    assert metrics.psnr(a, a) == float("inf")
    assert metrics.psnr(a + 0.1, a) == pytest.approx(20.0, abs=1e-4)


def test_ssim_identical_is_one():
    img = _board()
    assert metrics.ssim(img, img) == pytest.approx(1.0)


def test_ssim_matches_opencv_reference():
    img = _board()
    noisy = np.clip(img + RNG.normal(0, 0.05, img.shape), 0, 1).astype(np.float32)
    assert metrics.ssim(noisy, img) == pytest.approx(_ssim_opencv(noisy, img), abs=1e-5)


def test_ssim_symmetric_and_decreases_with_noise():
    img = _board()
    light = np.clip(img + RNG.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)
    heavy = np.clip(img + RNG.normal(0, 0.20, img.shape), 0, 1).astype(np.float32)
    assert metrics.ssim(light, img) == pytest.approx(metrics.ssim(img, light))
    assert 1.0 > metrics.ssim(light, img) > metrics.ssim(heavy, img) > 0.0


def test_ssim_inverted_image_is_negative():
    img = RNG.random((40, 50), dtype=np.float32)
    assert metrics.ssim(1.0 - img, img) < 0.0


def test_ssim_rgb_equals_gray():
    img = _board()
    noisy = np.clip(img + RNG.normal(0, 0.05, img.shape), 0, 1).astype(np.float32)
    rgb, noisy_rgb = np.dstack([img] * 3), np.dstack([noisy] * 3)
    assert metrics.ssim(noisy_rgb, rgb) == pytest.approx(metrics.ssim(noisy, img), abs=1e-5)


def test_ssim_map_shape():
    img = _board(60, 80)
    out = metrics.ssim_map(img, img)
    assert out.shape == (60 - 2 * R, 80 - 2 * R)
    assert out.dtype == np.float32


def test_ssim_region_only_counts_masked_pixels():
    img = _board()
    damaged = img.copy()
    damaged[:, 40:] = RNG.random((60, 40), dtype=np.float32)
    left = np.zeros(img.shape, bool)
    left[:, :25] = True  # far enough from the damaged half for an 11 x 11 window
    assert metrics.ssim(damaged, img, region=left) == pytest.approx(1.0)
    assert metrics.ssim(damaged, img, region=~left) < metrics.ssim(damaged, img) < 1.0
    assert np.isnan(metrics.ssim(damaged, img, region=np.zeros(img.shape, bool)))  # no pixel: no score
    border = np.zeros(img.shape, bool)
    border[:3, :] = True  # not empty, but entirely inside the cropped 5-pixel border
    assert np.isnan(metrics.ssim(damaged, img, region=border))
    with pytest.raises(ValueError):
        metrics.ssim(damaged, img, region=np.zeros((5, 5), bool))


def test_ssim_rejects_bad_inputs():
    with pytest.raises(ValueError):
        metrics.ssim(np.zeros((40, 40), np.float32), np.zeros((40, 41), np.float32))
    with pytest.raises(ValueError):
        metrics.ssim(np.zeros((8, 40), np.float32), np.zeros((8, 40), np.float32))


def test_recovered_area():
    known = np.zeros((4, 4), bool)
    known[:2] = True
    region = np.zeros((4, 4), bool)
    region[:, :2] = True
    assert metrics.recovered_area(known) == 0.5
    assert metrics.recovered_area(known, region) == 0.5
    assert metrics.recovered_area(known, np.zeros((4, 4), bool)) == 0.0
