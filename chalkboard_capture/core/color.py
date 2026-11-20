"""Color conversions.

Owner: board / illumination
"""

from __future__ import annotations

import numpy as np

# ITU-R BT.601 luma weights for the R, G, B channels.
_BT601 = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """RGB (H, W, 3) -> gray (H, W), ITU-R BT.601 weights (0.299, 0.587, 0.114).

    A gray image is returned unchanged.
    """
    if img.ndim == 2:
        return img
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"expected (H, W) or (H, W, 3), got shape {img.shape}")
    # Weighted sum over the channel axis; float32 weights keep a float32 result.
    return (img @ _BT601).astype(np.float32, copy=False)


def invert(img: np.ndarray) -> np.ndarray:
    """1 - img. Used to turn a chalkboard (bright strokes) into dark-ink-on-white."""
    # Subtract from a float32 scalar so a float32 image stays float32.
    return np.float32(1.0) - img
