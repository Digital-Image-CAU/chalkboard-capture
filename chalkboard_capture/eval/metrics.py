"""Evaluation metrics.

Owner: data / evaluation
"""

from __future__ import annotations

import numpy as np

from chalkboard_capture.core.color import rgb_to_gray
from chalkboard_capture.core.filters import gaussian_blur


def psnr(img: np.ndarray, ref: np.ndarray, region: np.ndarray | None = None) -> float:
    """Peak signal-to-noise ratio in dB, images in [0, 1].

    `region` is an optional bool (H, W) mask: only its pixels are compared.
    An empty region has no score: the result is NaN, never a number that looks real.
    """
    diff = img.astype(np.float64) - ref.astype(np.float64)
    if region is not None:
        if not region.any():
            return float("nan")
        diff = diff[region]
    mse = float(np.mean(diff**2))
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
    The 5-pixel border has no SSIM value, so region pixels there are not counted.
    When no region pixel is left the result is NaN, never a number that looks real.
    """
    values = ssim_map(img, ref)
    if region is None:
        return float(values.mean())
    if region.shape != img.shape[:2]:
        raise ValueError(f"region {region.shape} does not match the image {img.shape[:2]}")
    r = SSIM_RADIUS
    inner = region[r:-r, r:-r]
    return float(values[inner].mean()) if inner.any() else float("nan")


def mask_scores(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """IoU, precision, recall and F1 of a bool mask against a reference mask (True = instructor).

    Recall matters most for us: a missed instructor pixel is copied into the board.
    Two empty masks agree perfectly (all scores 1).
    """
    if pred.shape != truth.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {truth.shape}")
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = int(np.count_nonzero(pred & truth))
    n_pred, n_truth = int(np.count_nonzero(pred)), int(np.count_nonzero(truth))
    union = n_pred + n_truth - tp
    precision = tp / n_pred if n_pred else float(n_truth == 0)
    recall = tp / n_truth if n_truth else float(n_pred == 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "iou": tp / union if union else 1.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def recovered_area(known: np.ndarray, region: np.ndarray | None = None) -> float:
    """Fraction of the board (or of `region`) that has been recovered."""
    if region is None:
        return float(known.mean())
    return float(known[region].mean()) if region.any() else 0.0


def slide_change_pr(detected: list[int], truth: list[int], tolerance: int = 15) -> tuple[float, float]:
    """(precision, recall) of detected slide changes, matched one-to-one within `tolerance` frames.

    Each detection is matched to the closest unmatched ground-truth change within the tolerance.
    With no detections, precision is 1; with no ground truth, recall is 1.
    """
    unmatched = sorted(truth)
    matched = 0
    for d in sorted(detected):
        candidates = [t for t in unmatched if abs(t - d) <= tolerance]
        if candidates:
            unmatched.remove(min(candidates, key=lambda t: abs(t - d)))
            matched += 1
    precision = matched / len(detected) if detected else 1.0
    recall = matched / len(truth) if truth else 1.0
    return precision, recall
