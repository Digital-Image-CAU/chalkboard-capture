"""Stage 2 - board detection and perspective correction.

Owner: board / illumination (after enhancement works)
"""

from __future__ import annotations

import numpy as np


def detect_board(img: np.ndarray) -> np.ndarray | None:
    """Corners (4, 2) of the board region in (x, y), or None if not found."""
    raise NotImplementedError


def rectify(img: np.ndarray, corners: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Fronto-parallel view of the board. Default size (width, height) from corner distances."""
    raise NotImplementedError
