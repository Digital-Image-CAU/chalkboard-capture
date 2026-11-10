"""Stage 2 - illumination normalization and stroke extraction.

Owner: board / illumination

Output convention: always dark strokes on a white background, gray (H, W) in [0, 1].
"""

from __future__ import annotations

import numpy as np


def is_chalkboard(gray: np.ndarray) -> bool:
    """True if the board is dark (chalkboard), False if bright (whiteboard)."""
    raise NotImplementedError


def estimate_background(gray: np.ndarray, size: int = 21, sigma: float = 25.0) -> np.ndarray:
    """Illumination L: closing (removes dark strokes thinner than `size`) then Gaussian blur."""
    raise NotImplementedError


def normalize_illumination(gray: np.ndarray, size: int = 21, sigma: float = 25.0) -> np.ndarray:
    """gray / L, clipped to [0, 1]: flat background close to 1, strokes darker."""
    raise NotImplementedError


def adaptive_threshold(gray: np.ndarray, radius: int = 15, c: float = 0.03) -> np.ndarray:
    """Bool stroke mask: pixel < local mean (box_mean) - c."""
    raise NotImplementedError


def enhance_board(img: np.ndarray, chalkboard: bool | None = None, binarize: bool = False) -> np.ndarray:
    """Full Stage 2 enhancement of a board image (RGB or gray).

    Steps: gray -> invert if chalkboard (auto-detected when None) -> normalize illumination
    -> contrast stretch -> optionally adaptive threshold + remove small components.
    """
    raise NotImplementedError
