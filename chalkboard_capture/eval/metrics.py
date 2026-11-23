"""Evaluation metrics.

Owner: data / evaluation
"""

from __future__ import annotations

import numpy as np

from chalkboard_capture.core.color import rgb_to_gray
from chalkboard_capture.core.filters import gaussian_blur


def psnr(img: np.ndarray, ref: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB, images in [0, 1]."""
    mse = float(np.mean((img.astype(np.float64) - ref.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


SSIM_SIGMA = 1.5
SSIM_RADIUS = 5  # 11 x 11 window, as in Wang et al. 2004
SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2


def ssim_map(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-pixel SSIM of two images in [0, 1], float32 (H - 10, W - 10).

    Wang et al. 2004: local means, variances and covariance under an 11 x 11 Gaussian
    window (sigma=1.5), C1=(0.01)^2, C2=(0.03)^2. RGB inputs are converted to gray first.
    The 5-pixel border, where the window leaves the image, is cropped.
    """
    if img.shape != ref.shape:
        raise ValueError(f"shape mismatch: {img.shape} vs {ref.shape}")
    x = rgb_to_gray(img).astype(np.float32)
    y = rgb_to_gray(ref).astype(np.float32)
    r = SSIM_RADIUS
    if min(x.shape) <= 2 * r:
        raise ValueError(f"image too small for an {2 * r + 1} x {2 * r + 1} window: {x.shape}")

    def blur(a: np.ndarray) -> np.ndarray:
        return gaussian_blur(a, SSIM_SIGMA, radius=r)[r:-r, r:-r]

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x * mu_x
    var_y = blur(y * y) - mu_y * mu_y
    cov = blur(x * y) - mu_x * mu_y
    num = (2 * mu_x * mu_y + SSIM_C1) * (2 * cov + SSIM_C2)
    den = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2)
    return num / den


def ssim(img: np.ndarray, ref: np.ndarray, region: np.ndarray | None = None) -> float:
    """Mean SSIM (Gaussian window sigma=1.5, C1=(0.01)^2, C2=(0.03)^2), gray or RGB images.

    `region` is an optional bool (H, W) mask: only its pixels are averaged
    (e.g. the board area, or the pixels the accumulator has recovered).
    """
    values = ssim_map(img, ref)
    if region is None:
        return float(values.mean())
    r = SSIM_RADIUS
    inner = region[r:-r, r:-r]
    return float(values[inner].mean()) if inner.any() else 0.0


def recovered_area(known: np.ndarray, region: np.ndarray | None = None) -> float:
    """Fraction of the board (or of `region`) that has been recovered."""
    if region is None:
        return float(known.mean())
    return float(known[region].mean()) if region.any() else 0.0


def slide_change_pr(detected: list[int], truth: list[int], tolerance: int = 15) -> tuple[float, float]:
    """(precision, recall) of detected slide changes, matched one-to-one within `tolerance` frames."""
    raise NotImplementedError
