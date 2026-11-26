"""Stage 3 - masked background accumulation.

Owner: Stage 1 / accumulation and keyframes
"""

from __future__ import annotations

import numpy as np


class BoardAccumulator:
    """Reconstructed board, updated only where the instructor is not.

    board: float (H, W, C), the current reconstruction (None before the first update)
    known: bool (H, W), pixels seen at least once without the instructor
    Both are updated in place: copy them if you keep them. Zero storage
    with known=False is not an observed black pixel. Reset at scene changes;
    an occluded known pixel represents its last observation, not necessarily
    the board's current appearance.
    """

    def __init__(self) -> None:
        self.board: np.ndarray | None = None
        self.known: np.ndarray | None = None

    def reset(self) -> None:
        """Discard the current scene before processing a new board or camera view."""
        self.board = None
        self.known = None

    def update(self, frame: np.ndarray, mask: np.ndarray) -> None:
        """Copy the latest visible RGB observations. Unknown storage is zero, not evidence."""
        if not isinstance(frame, np.ndarray) or frame.dtype != np.float32:
            raise TypeError("frame must be a float32 NumPy array")
        if frame.ndim != 3 or frame.shape[-1] != 3 or not frame.size:
            raise ValueError("frame must have non-empty shape (H, W, 3)")
        if not (0 <= frame.min() and frame.max() <= 1):
            raise ValueError("frame must contain finite values in [0, 1]")
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise TypeError("mask must be a boolean NumPy array")
        if mask.shape != frame.shape[:2]:
            raise ValueError("mask must match the frame's spatial shape")
        if self.board is not None and self.board.shape != frame.shape:
            raise ValueError("frame shape changed; reset before processing a new scene")

        if self.board is None or self.known is None:
            self.board = np.zeros_like(frame)
            self.known = np.zeros(mask.shape, dtype=bool)
        visible = ~mask
        np.copyto(self.board, frame, where=visible[..., None])
        self.known |= visible

    @property
    def recovered_ratio(self) -> float:
        return 0.0 if self.known is None else float(self.known.mean())
