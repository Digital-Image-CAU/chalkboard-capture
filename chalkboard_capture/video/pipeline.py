"""Stage 3 - glue: mask -> accumulate -> keyframes -> enhance.

The mask function is injectable, so the classical mask and the neural baseline
run through exactly the same pipeline.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np

from chalkboard_capture.board.enhance import enhance_board
from chalkboard_capture.video.accumulate import BoardAccumulator
from chalkboard_capture.video.keyframes import select_keyframes
from chalkboard_capture.video.mask import InstructorMasker

MaskFn = Callable[[np.ndarray], np.ndarray]


def board_states(
    frames: Iterable[tuple[int, np.ndarray]], mask_fn: MaskFn, acc: BoardAccumulator
) -> Iterator[tuple[int, np.ndarray]]:
    for idx, frame in frames:
        acc.update(frame, mask_fn(frame))
        yield idx, acc.board


def process_video(
    frames: Iterable[tuple[int, np.ndarray]],
    mask_fn: MaskFn | None = None,
    threshold: float = 0.02,
    enhance: bool = True,
) -> list[tuple[int, np.ndarray]]:
    """Return the list of (frame_index, slide) for a lecture video."""
    mask_fn = mask_fn or InstructorMasker()
    acc = BoardAccumulator()
    keyframes = select_keyframes(board_states(frames, mask_fn, acc), threshold)
    if enhance:
        keyframes = [(i, enhance_board(b)) for i, b in keyframes]
    return keyframes
