"""Morphology with a square structuring element of odd `size`.

Owner: instructor mask

Works on both bool masks (returns bool) and float gray images (min / max filters).
Borders: replicate the edge (`np.pad(..., mode="edge")`).
Tip: min/max filters are separable (rows then columns); for bool masks,
dilate = box_sum > 0 and erode = box_sum == size*size, with the integral image.
"""

from __future__ import annotations

import numpy as np


def _min_max_filter(img: np.ndarray, size: int, reduce: np.ufunc) -> np.ndarray:
    """Apply a square min/max filter as two one-dimensional passes."""
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
        raise ValueError("size must be a positive odd integer")
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if img.ndim != 2 or 0 in img.shape:
        raise ValueError("img must be a non-empty 2D array")
    if size == 1:
        return img.copy()

    radius = size // 2
    height, width = img.shape
    padded = np.pad(img, ((0, 0), (radius, radius)), mode="edge")
    horizontal = padded[:, :width].copy()
    for offset in range(1, size):
        reduce(horizontal, padded[:, offset:offset + width], out=horizontal)

    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    result = padded[:height, :].copy()
    for offset in range(1, size):
        reduce(result, padded[offset:offset + height, :], out=result)
    return result


def erode(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Local minimum over a size x size window."""
    return _min_max_filter(img, size, np.minimum)


def dilate(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Local maximum over a size x size window."""
    return _min_max_filter(img, size, np.maximum)


def opening(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Erode then dilate: removes small / thin bright structures (noise, chalk strokes in a mask)."""
    return dilate(erode(img, size), size)


def closing(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Dilate then erode: fills small dark holes and gaps."""
    return erode(dilate(img, size), size)
