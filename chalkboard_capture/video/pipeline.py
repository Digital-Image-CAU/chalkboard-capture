"""Stage 3 - glue: mask -> accumulate -> keyframes -> enhance.

The mask function is injectable, so the classical mask and the neural baseline
run through exactly the same pipeline.

The video is split into scenes at camera cuts (most of the picture changes at
once). Each scene gets an empty accumulator (`reset`), so a board from one view is
never mixed with another; recordings on a tripod are a single scene.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np

from chalkboard_capture.board.enhance import enhance_board
from chalkboard_capture.core import filters
from chalkboard_capture.core.color import rgb_to_gray
from chalkboard_capture.video.accumulate import BoardAccumulator
from chalkboard_capture.video.keyframes import select_keyframes_known
from chalkboard_capture.video.mask import InstructorMasker

MaskFn = Callable[[np.ndarray], np.ndarray]

CUT_WIDTH = 160        # width of the copy used to detect camera cuts
CUT_PIXEL = 0.15       # gray difference that counts as "this pixel changed"
CUT_FRACTION = 0.6     # more than this fraction of pixels changed -> camera cut


def _thumb(frame: np.ndarray) -> np.ndarray:
    return filters.downsample_mean(rgb_to_gray(frame), max(1, round(frame.shape[1] / CUT_WIDTH)))


def is_cut(prev: np.ndarray, cur: np.ndarray, fraction: float = CUT_FRACTION) -> bool:
    """Camera cut between two thumbnails: most of the picture changed at once.

    An instructor walking in front of the board changes far less than `fraction`.
    """
    if prev.shape != cur.shape:
        return True
    return float(np.mean(np.abs(prev - cur) > CUT_PIXEL)) > fraction


def board_states(
    frames: Iterable[tuple[int, np.ndarray]], mask_fn: MaskFn, acc: BoardAccumulator
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """(frame_index, board, known) after each frame. Both arrays are updated in place."""
    for idx, frame in frames:
        acc.update(frame, mask_fn(frame))
        yield idx, acc.board, acc.known


def split_scenes(
    frames: Iterable[tuple[int, np.ndarray]], fraction: float = CUT_FRACTION
) -> Iterator[Iterator[tuple[int, np.ndarray]]]:
    """Lazily split a frame stream at camera cuts.

    Yields one iterator per scene; each must be consumed before asking for the next.
    """
    source = iter(frames)
    pending = next(source, None)
    while pending is not None:
        first, pending = pending, None

        def scene(first: tuple[int, np.ndarray] = first) -> Iterator[tuple[int, np.ndarray]]:
            nonlocal pending
            prev = _thumb(first[1])
            yield first
            for idx, frame in source:
                thumb = _thumb(frame)
                if is_cut(prev, thumb, fraction):
                    pending = (idx, frame)
                    return
                prev = thumb
                yield idx, frame

        current = scene()
        yield current
        for _ in current:  # drain what the caller did not read
            pass


def processing_size(width: int, height: int, target: int = 640) -> tuple[int, int]:
    """(width, height) of the reduced copy the offline mask works on: `target` wide."""
    if width <= target:
        return width, height
    return target, max(1, round(height * target / width))


def offline_mask(
    reader: Callable[[int], tuple[int, np.ndarray]],
    *,
    fps: float,
    frame_count: int,
    step: int,
    size: tuple[int, int],
    start: int = 0,
    stop: int | None = None,
    preset: str = "P1",
) -> MaskFn:
    """OfflineInstructorMasker as a pipeline mask function, fed with reduced frames.

    `reader(index)` returns the reduced frame (`size`), e.g. io.GridReader. The mask is
    computed at that size (where the masker works anyway) and scaled back to each full
    frame by nearest neighbor. Unlike the masker's own __call__, the frame is not read
    a second time to check it: the pipeline frames and the reader follow the same grid.
    """
    from chalkboard_capture.video.mask import OfflineInstructorMasker

    masker = OfflineInstructorMasker(reader, fps=fps, frame_count=frame_count, step=step,
                                     start=start, stop=stop, processing_size=size, preset=preset)
    grid: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def mask_fn(frame: np.ndarray) -> np.ndarray:
        index = masker.next_frame_index
        if index is None:
            raise RuntimeError("more frames than the video has")
        _, small = reader(index)
        mask = masker.mask_frame(index, small)
        shape = frame.shape[:2]
        if shape not in grid:
            y = np.arange(shape[0], dtype=np.int64) * mask.shape[0] // shape[0]
            x = np.arange(shape[1], dtype=np.int64) * mask.shape[1] // shape[1]
            grid[shape] = (y[:, None], x[None, :])
        return mask[grid[shape]]

    return mask_fn


def fill_unknown(board: np.ndarray, known: np.ndarray | None) -> np.ndarray:
    """Board with never-seen pixels set to the median board color (not black)."""
    if known is None or known.all() or not known.any():
        return board
    out = board.copy()
    out[~known] = np.median(board[known], axis=0)
    return out


def process_video(
    frames: Iterable[tuple[int, np.ndarray]],
    mask_fn: MaskFn | None = None,
    threshold: float = 0.02,
    enhance: bool = True,
    cut_fraction: float = CUT_FRACTION,
    min_age: int = 0,
) -> list[tuple[int, np.ndarray]]:
    """Return the list of (frame_index, slide) for a lecture video.

    `min_age` (frames): writing must have been on the board this long for its
    disappearance to count as an erasure (keyframes.select_keyframes).

    Without `mask_fn`, each scene gets a new InstructorMasker. A given `mask_fn` is
    used for the whole video.
    """
    acc = BoardAccumulator()
    keyframes: list[tuple[int, np.ndarray]] = []
    for scene in split_scenes(frames, cut_fraction):
        acc.reset()
        states = board_states(scene, mask_fn or InstructorMasker(), acc)
        for idx, board, known in select_keyframes_known(states, threshold, min_age):
            keyframes.append((idx, enhance_board(fill_unknown(board, known)) if enhance else board))
    return keyframes
