"""Histogram operations on gray images in [0, 1].

Owner: board / illumination
"""

from __future__ import annotations

import numpy as np


def histogram(img: np.ndarray, bins: int = 256) -> np.ndarray:
    """Counts of the values of `img` in `bins` equal bins over [0, 1]."""
    raise NotImplementedError


def otsu_threshold(img: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold (maximizes between-class variance), returned as a value in [0, 1]."""
    raise NotImplementedError


def stretch(img: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Linear contrast stretch: percentile `low` -> 0, percentile `high` -> 1, clipped."""
    raise NotImplementedError
