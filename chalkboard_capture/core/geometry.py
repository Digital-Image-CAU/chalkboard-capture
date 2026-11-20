"""Perspective geometry. Points are (x, y) float arrays.

Owner: board / illumination (board detection comes later in Stage 2)
"""

from __future__ import annotations

import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left. Shape (4, 2)."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f"expected 4 points of shape (4, 2), got {pts.shape}")
    # Sort by angle around the centroid. With y pointing down, increasing angle
    # goes clockwise on screen: right -> bottom -> left -> top. This works for any
    # convex quadrilateral, even one rotated by 45 degrees, where the usual
    # "smallest x + y is top-left" trick alone can pick the same point twice.
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    # Start the cycle at the top-left corner: the one closest to the image origin.
    start = np.argmin(clockwise.sum(axis=1))
    return np.roll(clockwise, -start, axis=0)


def find_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 homography H mapping src -> dst (4+ point pairs, DLT with SVD), H[2, 2] = 1."""
    raise NotImplementedError


def warp_perspective(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp `img` with H into an output of size (width, height).

    Inverse mapping: for each output pixel, apply H^-1 and sample the input bilinearly.
    """
    raise NotImplementedError
