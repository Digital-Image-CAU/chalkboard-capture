"""Color conversions.

Owner: board / illumination
"""

from __future__ import annotations

import numpy as np


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """RGB (H, W, 3) -> gray (H, W), ITU-R BT.601 weights (0.299, 0.587, 0.114).

    A gray image is returned unchanged.
    """
    if img.ndim == 2:
        return img
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (img[..., :3] @ weights).astype(np.float32)


def invert(img: np.ndarray) -> np.ndarray:
    """1 - img. Used to turn a chalkboard (bright strokes) into dark-ink-on-white."""
    return (1.0 - img).astype(np.float32)
