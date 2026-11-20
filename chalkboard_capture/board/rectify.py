"""Stage 2 - board detection and perspective correction.

Owner: board / illumination (after enhancement works)
"""

from __future__ import annotations

import numpy as np

from chalkboard_capture.core import geometry


def detect_board(img: np.ndarray) -> np.ndarray | None:
    """Corners (4, 2) of the board region in (x, y), or None if not found."""
    raise NotImplementedError


def output_size(corners: np.ndarray) -> tuple[int, int]:
    """(width, height) of the rectified board: the longer of each pair of opposite edges."""
    tl, tr, br, bl = geometry.order_corners(corners)
    # Taking the longer edge keeps the resolution of the side nearest to the camera,
    # so strokes are not shrunk. The true aspect ratio of the board cannot be known
    # from 4 points alone (it needs the camera focal length); this is the usual
    # approximation and is close for moderate angles.
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(1, int(round(width))), max(1, int(round(height)))


def rectify(img: np.ndarray, corners: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Fronto-parallel view of the board. Default size (width, height) from corner distances."""
    # Corners may come from detect_board or be given by hand, in any order.
    corners = geometry.order_corners(corners)
    width, height = output_size(corners) if size is None else size
    # The 4 corners go to the 4 corners of the output rectangle (pixel centers).
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                      dtype=np.float64)
    H = geometry.find_homography(corners, target)
    return geometry.warp_perspective(img, H, (width, height))
