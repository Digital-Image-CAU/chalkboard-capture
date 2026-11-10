"""Stage 3 - instructor mask (classical).

Owner: instructor mask

Mask convention: bool (H, W), True = instructor. Better too big than too small.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def median_background(frames: np.ndarray) -> np.ndarray:
    """Temporal median of a stack (N, H, W, C) -> (H, W, C)."""
    raise NotImplementedError


def difference_mask(a: np.ndarray, b: np.ndarray, threshold: float = 0.12) -> np.ndarray:
    """Max over channels of |a - b| > threshold."""
    raise NotImplementedError


def clean_mask(
    mask: np.ndarray,
    open_size: int = 5,
    close_size: int = 25,
    min_area_ratio: float = 0.01,
    dilate_size: int = 15,
) -> np.ndarray:
    """opening (removes strokes/noise) -> closing (fills body) -> remove small
    components -> fill holes -> safety dilation."""
    raise NotImplementedError


class InstructorMasker:
    """Stateful mask function: call it on each frame, get the instructor mask.

    Keeps the last `window` sampled frames to build the median background,
    and combines background difference with frame difference.
    """

    def __init__(self, window: int = 30, sample_every: int = 10, threshold: float = 0.12):
        self.window = window
        self.sample_every = sample_every
        self.threshold = threshold
        self._buffer: deque[np.ndarray] = deque(maxlen=window)
        self._prev: np.ndarray | None = None
        self._count = 0

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError
