"""Tests for the primitives. OpenCV is allowed here as a reference implementation only.
Borders are excluded from comparisons (border handling may differ)."""

import cv2
import numpy as np

from chalkboard_capture.core import color, components, filters, histogram, morphology

RNG = np.random.default_rng(0)
IMG = RNG.random((40, 50), dtype=np.float32)
B = 8  # border excluded from comparisons


def test_rgb_to_gray():
    rgb = RNG.random((5, 6, 3), dtype=np.float32)
    expected = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    np.testing.assert_allclose(color.rgb_to_gray(rgb), expected, atol=1e-5)


def test_rgb_to_gray_keeps_gray_and_dtype():
    # A gray image passes through unchanged; an RGB image gives float32 (H, W).
    assert color.rgb_to_gray(IMG) is IMG
    rgb = RNG.random((5, 6, 3), dtype=np.float32)
    out = color.rgb_to_gray(rgb)
    assert out.shape == (5, 6) and out.dtype == np.float32


def test_invert():
    # 0 <-> 1, applying it twice gives the input back, dtype is preserved.
    np.testing.assert_array_equal(color.invert(np.array([0.0, 1.0], np.float32)), [1.0, 0.0])
    np.testing.assert_allclose(color.invert(color.invert(IMG)), IMG, atol=1e-6)
    assert color.invert(IMG).dtype == np.float32


def test_box_mean():
    r = 3
    expected = cv2.blur(IMG, (2 * r + 1, 2 * r + 1))
    np.testing.assert_allclose(filters.box_mean(IMG, r)[B:-B, B:-B], expected[B:-B, B:-B], atol=1e-5)


def test_integral_image():
    # S[y, x] is the sum of img[:y, :x], with a leading row and column of zeros.
    s = filters.integral_image(IMG)
    assert s.shape == (IMG.shape[0] + 1, IMG.shape[1] + 1) and s.dtype == np.float64
    assert not s[0].any() and not s[:, 0].any()
    np.testing.assert_allclose(s[-1, -1], IMG.sum(dtype=np.float64), rtol=1e-9)
    np.testing.assert_allclose(s[7, 11], IMG[:7, :11].sum(dtype=np.float64), rtol=1e-9)


def test_box_mean_shapes_and_borders():
    # Color images are filtered per channel, radius 0 is the identity,
    # and a constant image stays constant, borders included.
    rgb = RNG.random((20, 30, 3), dtype=np.float32)
    out = filters.box_mean(rgb, 2)
    assert out.shape == rgb.shape and out.dtype == np.float32
    np.testing.assert_allclose(out[..., 1], filters.box_mean(rgb[..., 1], 2), atol=1e-6)
    np.testing.assert_allclose(filters.box_mean(IMG, 0), IMG)
    np.testing.assert_allclose(filters.box_mean(np.full((10, 12), 0.3, np.float32), 4), 0.3, atol=1e-6)


def test_gaussian_blur():
    sigma, r = 1.5, 6
    expected = cv2.GaussianBlur(IMG, (2 * r + 1, 2 * r + 1), sigma)
    out = filters.gaussian_blur(IMG, sigma, radius=r)
    np.testing.assert_allclose(out[B:-B, B:-B], expected[B:-B, B:-B], atol=1e-4)


def test_erode_dilate():
    k = np.ones((5, 5), np.uint8)
    np.testing.assert_allclose(morphology.erode(IMG, 5)[B:-B, B:-B], cv2.erode(IMG, k)[B:-B, B:-B])
    np.testing.assert_allclose(morphology.dilate(IMG, 5)[B:-B, B:-B], cv2.dilate(IMG, k)[B:-B, B:-B])


def test_label():
    mask = np.zeros((20, 20), bool)
    mask[2:5, 2:5] = True
    mask[10:15, 10:12] = True
    mask[5, 5] = True  # diagonal neighbour of the first square
    _, n8 = components.label(mask, connectivity=8)
    _, n4 = components.label(mask, connectivity=4)
    assert (n8, n4) == (2, 3)


def test_otsu_bimodal():
    img = np.concatenate([np.full(500, 0.2), np.full(500, 0.8)]).astype(np.float32)
    assert 0.2 < histogram.otsu_threshold(img) < 0.8
