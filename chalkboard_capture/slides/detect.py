"""Stage 1 - slide-change detection and keyframe extraction.

Owner: architecture / Stage 1 (later: accumulation and keyframes)
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass
class Slide:
    start: int          # index of the first frame of the slide
    end: int            # index of the last frame before the change
    image: np.ndarray   # final annotated state (last complete frame)


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two frames (gray, in [0, 1])."""
    raise NotImplementedError


def annotation_mask(clean: np.ndarray, annotated: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """Bool mask of the annotations: pixels that differ from the first, clean frame."""
    raise NotImplementedError


def extract_slides(frames: Iterable[tuple[int, np.ndarray]], threshold: float = 0.05) -> list[Slide]:
    """Split the recording into slides and keep the last annotated frame of each one.

    `frames` comes from `io.iter_frames`. A slide change is a large frame difference;
    annotations only change a small area, so they stay under the threshold.
    """
    raise NotImplementedError
