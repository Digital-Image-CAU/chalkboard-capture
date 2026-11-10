"""Evaluation metrics.

Owner: data / evaluation
"""

from __future__ import annotations

import numpy as np


def psnr(img: np.ndarray, ref: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB, images in [0, 1]."""
    mse = float(np.mean((img.astype(np.float64) - ref.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def ssim(img: np.ndarray, ref: np.ndarray) -> float:
    """Mean SSIM (Gaussian window sigma=1.5, C1=(0.01)^2, C2=(0.03)^2), gray images."""
    raise NotImplementedError


def recovered_area(known: np.ndarray, region: np.ndarray | None = None) -> float:
    """Fraction of the board (or of `region`) that has been recovered."""
    if region is None:
        return float(known.mean())
    return float(known[region].mean()) if region.any() else 0.0


def slide_change_pr(detected: list[int], truth: list[int], tolerance: int = 15) -> tuple[float, float]:
    """(precision, recall) of detected slide changes, matched one-to-one within `tolerance` frames."""
    raise NotImplementedError
