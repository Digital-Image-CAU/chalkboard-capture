"""Histogram operations on gray images in [0, 1].

Owner: board / illumination
"""

from __future__ import annotations

import numpy as np


def histogram(img: np.ndarray, bins: int = 256) -> np.ndarray:
    """Counts of the values of `img` in `bins` equal bins over [0, 1]."""
    if bins < 1:
        raise ValueError("bins must be a positive integer")
    # Bin i covers [i / bins, (i + 1) / bins); the value 1.0 goes into the last bin.
    index = np.clip((img * bins).astype(np.int64), 0, bins - 1)
    return np.bincount(index.ravel(), minlength=bins)


def otsu_threshold(img: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold (maximizes between-class variance), returned as a value in [0, 1]."""
    counts = histogram(img, bins).astype(np.float64)
    prob = counts / counts.sum()
    centers = (np.arange(bins) + 0.5) / bins

    # For every split "bins 0..k vs k+1..": class-0 weight and cumulative mean.
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_total * omega - mu) ** 2 / (omega * (1.0 - omega))
    between = np.nan_to_num(between, nan=0.0, posinf=0.0)

    if between.max() <= 0:
        # Single-valued image: no split separates two classes.
        return float(mu_total)
    # Several splits can tie (empty bins between two modes): take the middle one.
    best = np.flatnonzero(between >= between.max() * (1 - 1e-12))
    k = int(best[len(best) // 2])
    # Class 0 is bins 0..k, so the threshold is the upper edge of bin k.
    return (k + 1) / bins


def stretch(img: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Linear contrast stretch: percentile `low` -> 0, percentile `high` -> 1, clipped."""
    if not 0 <= low < high <= 100:
        raise ValueError("need 0 <= low < high <= 100")
    lo, hi = np.percentile(img, [low, high])
    if hi - lo < 1e-6:
        # Flat image: nothing to stretch.
        return np.clip(img, 0, 1).astype(np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)
