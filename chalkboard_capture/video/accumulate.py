"""Stage 3 - masked background accumulation.

Owner: Stage 1 / accumulation and keyframes
"""

from __future__ import annotations

import numpy as np


class BoardAccumulator:
    """Reconstructed board, updated only where the instructor is not.

    board: float (H, W, C), the current reconstruction (None before the first update)
    known: bool (H, W), pixels seen at least once without the instructor
    Both are updated in place: copy them if you keep them.
    """

    def __init__(self) -> None:
        self.board: np.ndarray | None = None
        self.known: np.ndarray | None = None

    def update(self, frame: np.ndarray, mask: np.ndarray) -> None:
        """Copy (or blend) frame pixels where mask is False into `board`; update `known`."""
        raise NotImplementedError

    @property
    def recovered_ratio(self) -> float:
        return 0.0 if self.known is None else float(self.known.mean())
