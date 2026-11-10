"""Stage 3 - keyframe selection (new board state: writing or erasing).

Owner: Stage 1 / accumulation and keyframes
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def content_change(prev: np.ndarray, cur: np.ndarray) -> float:
    """How much the board content changed between two reconstructed boards."""
    raise NotImplementedError


def select_keyframes(
    states: Iterable[tuple[int, np.ndarray]], threshold: float = 0.02
) -> list[tuple[int, np.ndarray]]:
    """Return (frame_index, board) for each distinct board state.

    The boards in `states` are mutated by the accumulator: store copies.
    """
    raise NotImplementedError
