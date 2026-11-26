"""Tests for the primitives. OpenCV is allowed here as a reference implementation only.
Borders are excluded from comparisons (border handling may differ)."""

import cv2
import numpy as np

import pytest

from chalkboard_capture.core import color, components, filters, geometry, histogram, morphology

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


def test_downsample_mean():
    # Same as OpenCV INTER_AREA when the size divides; partial blocks at the end are kept
    # (edge replicated); color channels are averaged separately.
    out = filters.downsample_mean(IMG, 5)
    assert out.shape == (8, 10) and out.dtype == np.float32
    np.testing.assert_allclose(out, cv2.resize(IMG, (10, 8), interpolation=cv2.INTER_AREA), atol=1e-6)
    odd = filters.downsample_mean(IMG[:39, :47], 4)
    assert odd.shape == (10, 12)
    # Last block: rows 36-38 and columns 44-46, the last row / column counted twice.
    last = IMG[[36, 37, 38, 38]][:, [44, 45, 46, 46]]
    np.testing.assert_allclose(odd[-1, -1], last.mean(), rtol=1e-5)
    rgb = RNG.random((20, 30, 3), dtype=np.float32)
    np.testing.assert_allclose(filters.downsample_mean(rgb, 2)[..., 1],
                               filters.downsample_mean(rgb[..., 1], 2), atol=1e-6)


def test_gaussian_kernel1d():
    # Odd length 2r+1 (default r = int(4 sigma + 0.5)), sums to 1, symmetric, peak at the center.
    k = filters.gaussian_kernel1d(1.5)
    assert len(k) == 2 * int(4 * 1.5 + 0.5) + 1
    np.testing.assert_allclose(k.sum(), 1.0)
    np.testing.assert_allclose(k, k[::-1])
    assert np.argmax(k) == len(k) // 2
    assert len(filters.gaussian_kernel1d(2.0, radius=3)) == 7


def test_convolve2d():
    # Correlation (no kernel flip) with reflect borders, same as cv2.filter2D, on the whole image.
    kernel = RNG.random((3, 5)).astype(np.float32)
    expected = cv2.filter2D(IMG, -1, kernel)
    np.testing.assert_allclose(filters.convolve2d(IMG, kernel), expected, atol=1e-5)


def test_separable_filter_matches_convolve2d():
    # A separable filter equals a 2D correlation with the outer product of its kernels.
    k_rows, k_cols = RNG.random(5), RNG.random(3)
    sep = filters.separable_filter(IMG, k_rows, k_cols)
    full = filters.convolve2d(IMG, np.outer(k_rows, k_cols))
    np.testing.assert_allclose(sep, full, atol=1e-5)


def test_gaussian_blur_color():
    # Color images keep their shape and are blurred channel by channel.
    rgb = RNG.random((20, 30, 3), dtype=np.float32)
    out = filters.gaussian_blur(rgb, 2.0)
    assert out.shape == rgb.shape and out.dtype == np.float32
    np.testing.assert_allclose(out[..., 2], filters.gaussian_blur(rgb[..., 2], 2.0), atol=1e-6)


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


def test_otsu_matches_opencv():
    # On 8-bit levels, bin k of our 256-bin histogram is gray level k, and OpenCV's
    # threshold t means "class 0 = levels <= t", so our value is (t + 1) / 256.
    u8 = np.concatenate([RNG.normal(70, 15, 3000), RNG.normal(170, 25, 2000)])
    u8 = np.clip(u8, 0, 255).astype(np.uint8).reshape(50, 100)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(histogram.otsu_threshold(u8.astype(np.float32) / 255) * 256 - (t + 1)) <= 1


def test_histogram():
    # Every pixel is counted once; 0 goes to the first bin and 1 to the last.
    h = histogram.histogram(IMG, 16)
    assert len(h) == 16 and h.sum() == IMG.size
    np.testing.assert_array_equal(h, np.histogram(IMG, bins=16, range=(0, 1))[0])
    h = histogram.histogram(np.array([0.0, 1.0], np.float32), 4)
    np.testing.assert_array_equal(h, [1, 0, 0, 1])


def test_stretch():
    # Percentiles low/high map to 0/1, output is clipped float32; a flat image is unchanged.
    img = (0.4 + 0.2 * IMG).astype(np.float32)
    out = histogram.stretch(img, 1, 99)
    assert out.dtype == np.float32 and out.min() == 0 and out.max() == 1
    np.testing.assert_allclose(np.percentile(out, [1, 99]), [0, 1], atol=1e-5)
    np.testing.assert_allclose(histogram.stretch(np.full((4, 4), 0.5, np.float32)), 0.5)


# A board seen at an angle: top-left, top-right, bottom-right, bottom-left in (x, y).
QUAD = np.array([[120, 80], [900, 140], [860, 620], [90, 700]], np.float64)


def test_order_corners_any_input_order():
    # Every permutation of the 4 corners gives the same TL, TR, BR, BL order.
    for perm in [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]]:
        np.testing.assert_array_equal(geometry.order_corners(QUAD[perm]), QUAD)


def test_order_corners_rotated_45():
    # A diamond: top and left tie on x + y; the result must still be 4 distinct
    # points in clockwise order (here starting at the top one).
    diamond = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], np.float64)
    out = geometry.order_corners(diamond[[2, 3, 0, 1]])
    assert len({tuple(p) for p in out}) == 4    # no point picked twice
    np.testing.assert_array_equal(out, diamond)


def test_order_corners_bad_shape():
    with pytest.raises(ValueError):
        geometry.order_corners(np.zeros((3, 2)))


# Rectified board: 800 x 600 rectangle, same corner order as QUAD.
RECT = np.array([[0, 0], [799, 0], [799, 599], [0, 599]], np.float64)


def test_find_homography_matches_opencv():
    # 4 pairs: the exact solution, same as cv2.getPerspectiveTransform.
    H = geometry.find_homography(QUAD, RECT)
    expected = cv2.getPerspectiveTransform(QUAD.astype(np.float32), RECT.astype(np.float32))
    assert H.shape == (3, 3) and H[2, 2] == 1
    np.testing.assert_allclose(H, expected, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(geometry.apply_homography(H, QUAD), RECT, atol=1e-6)


def test_find_homography_many_points():
    # More than 4 exact pairs (grid points of the board) recover the same H.
    H = geometry.find_homography(QUAD, RECT)
    gx, gy = np.meshgrid(np.linspace(0, 799, 5), np.linspace(0, 599, 4))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    src = geometry.apply_homography(np.linalg.inv(H), grid)
    np.testing.assert_allclose(geometry.find_homography(src, grid), H, rtol=1e-6, atol=1e-9)


def test_find_homography_inverse_and_errors():
    # dst -> src is the inverse matrix; too few points or collinear points are rejected.
    H = geometry.find_homography(QUAD, RECT)
    H_back = geometry.find_homography(RECT, QUAD)
    np.testing.assert_allclose(H @ H_back / (H @ H_back)[2, 2], np.eye(3), atol=1e-9)
    with pytest.raises(ValueError):
        geometry.find_homography(QUAD[:3], RECT[:3])
    with pytest.raises(ValueError):
        line = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], np.float64)
        geometry.find_homography(line, RECT)
    with pytest.raises(ValueError):
        three_on_a_line = np.array([[0, 0], [1, 1], [2, 2], [10, 3]], np.float64)
        geometry.find_homography(three_on_a_line, RECT)


def test_warp_perspective_identity_and_shift():
    # Identity keeps the image; an integer shift moves it exactly, uncovered pixels are 0.
    np.testing.assert_allclose(geometry.warp_perspective(IMG, np.eye(3), (50, 40)), IMG, atol=1e-6)
    shift = np.array([[1, 0, 3], [0, 1, 2], [0, 0, 1]], np.float64)
    out = geometry.warp_perspective(IMG, shift, (50, 40))
    np.testing.assert_allclose(out[2:, 3:], IMG[:-2, :-3], atol=1e-6)
    assert not out[:2].any() and not out[:, :3].any()


def test_warp_perspective_matches_opencv():
    # A board quad warped to a rectangle: same as OpenCV on the whole output,
    # borders included (both treat the outside of the input as 0).
    img = filters.gaussian_blur(RNG.random((720, 960), dtype=np.float32), 3.0)
    H = geometry.find_homography(QUAD, RECT)
    out = geometry.warp_perspective(img, H, (800, 600))
    expected = cv2.warpPerspective(img, H, (800, 600), flags=cv2.INTER_LINEAR)
    assert out.shape == (600, 800) and out.dtype == np.float32
    np.testing.assert_allclose(out, expected, atol=1e-4)


def test_warp_perspective_any_scale_of_h():
    # H and -2 H are the same homography: the sign of w must not matter.
    H = geometry.find_homography(QUAD, RECT)
    img = RNG.random((720, 960), dtype=np.float32)
    out = geometry.warp_perspective(img, H, (800, 600))
    assert out.any()
    np.testing.assert_allclose(geometry.warp_perspective(img, -2 * H, (800, 600)), out, atol=1e-6)


def test_warp_perspective_moves_points_and_color():
    # A bright dot at a source point lands at H(point); color channels are warped alike.
    rgb = np.zeros((720, 960, 3), np.float32)
    point = np.array([[400.0, 300.0]])
    rgb[298:303, 398:403] = [1.0, 0.5, 0.25]
    H = geometry.find_homography(QUAD, RECT)
    out = geometry.warp_perspective(rgb, H, (800, 600))
    assert out.shape == (600, 800, 3)
    x, y = np.round(geometry.apply_homography(H, point)[0]).astype(int)
    np.testing.assert_allclose(out[y, x], [1.0, 0.5, 0.25], atol=1e-3)
    np.testing.assert_allclose(out[..., 1], geometry.warp_perspective(rgb[..., 1], H, (800, 600)), atol=1e-6)
