"""Morphology with a square structuring element of odd `size`.

Owner: instructor mask

Works on both bool masks (returns bool) and float gray images (min / max filters).
Borders: replicate the edge (`np.pad(..., mode="edge")`).
Tip: min/max filters are separable (rows then columns); for bool masks,
dilate = box_sum > 0 and erode = box_sum == size*size, with the integral image.
"""

from __future__ import annotations

import numpy as np


def erode(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Local minimum over a size x size window."""
    raise NotImplementedError


def dilate(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Local maximum over a size x size window."""
    raise NotImplementedError


def opening(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Erode then dilate: removes small / thin bright structures (noise, chalk strokes in a mask)."""
    return dilate(erode(img, size), size)


def closing(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Dilate then erode: fills small dark holes and gaps."""
    return erode(dilate(img, size), size)
