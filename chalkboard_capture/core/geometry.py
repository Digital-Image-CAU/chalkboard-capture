"""Perspective geometry. Points are (x, y) float arrays.

Owner: board / illumination (board detection comes later in Stage 2)
"""

from __future__ import annotations

import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left. Shape (4, 2)."""
    raise NotImplementedError


def find_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 homography H mapping src -> dst (4+ point pairs, DLT with SVD), H[2, 2] = 1."""
    raise NotImplementedError


def warp_perspective(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp `img` with H into an output of size (width, height).

    Inverse mapping: for each output pixel, apply H^-1 and sample the input bilinearly.
    """
    raise NotImplementedError
