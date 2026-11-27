"""Stage 3 - keyframe selection (new board state: writing or erasing).

Owner: Stage 1 / accumulation and keyframes

A lecture board fills up while the instructor writes, then is (partly) erased.
The useful pictures for a student are the board just *before* each erasure, when
it holds the most content, plus the board at the end of the video. So:

1. Each reconstructed board is reduced to an "ink" map: on a ~320 px wide copy,
   the pixels that differ from their neighborhood (chalk on a dark board or marker
   on a white one, the sign does not matter). Pixels never seen yet (`known`
   False) are ignored, so the board filling up as the instructor moves is just
   more content, not a change.
2. The most complete state since the last keyframe is kept (a copy: the
   accumulator updates its board in place).
3. When a large part of that state's ink has disappeared, it was erased: the kept
   state becomes a keyframe, and the current state starts the next one.
4. At the end, the kept state is the last keyframe.

A new keyframe is only emitted if it differs from the previous one by more than
`threshold` (fraction of the board area), so the same board is never output twice.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from chalkboard_capture.core import filters, morphology
from chalkboard_capture.core.color import rgb_to_gray

INK_WIDTH = 320          # width of the copy the ink is measured on
INK_RADIUS = 4           # neighborhood radius (pixels of that copy), a few stroke widths
INK_CONTRAST = 0.06      # |gray - local mean| above this is ink
ERASED = 0.2             # fraction of the kept ink gone -> it was erased
CONTINUES = 0.05         # at most this fraction gone -> same board, more writing


def _factor(shape: tuple[int, ...]) -> int:
    return max(1, round(shape[1] / INK_WIDTH))


def ink_map(board: np.ndarray, known: np.ndarray | None = None) -> np.ndarray:
    """Bool map of the strokes on a reduced copy of `board` (H, W, 3) or (H, W).

    Polarity-free: a pixel is ink when it differs by more than INK_CONTRAST from the
    mean of its neighborhood. With `known`, pixels whose neighborhood touches an
    unknown pixel are not ink (the edge of an unknown area is not writing).
    """
    factor = _factor(board.shape)
    gray = filters.downsample_mean(rgb_to_gray(board), factor)
    ink = np.abs(gray - filters.box_mean(gray, INK_RADIUS)) > INK_CONTRAST
    if known is not None:
        valid = filters.downsample_mean(known.astype(np.float32), factor) >= 1.0
        ink &= morphology.erode(valid, 2 * INK_RADIUS + 1)
    return ink


def content_change(
    prev: np.ndarray, cur: np.ndarray, known: np.ndarray | None = None
) -> float:
    """How much the board content changed between two reconstructed boards.

    Fraction of the (reduced) board area where ink appeared or disappeared, in [0, 1].
    `known` (bool, H, W) restricts the comparison to pixels seen in both boards.
    """
    if prev.shape != cur.shape:
        raise ValueError(f"boards differ in shape: {prev.shape} vs {cur.shape}")
    a, b = ink_map(prev, known), ink_map(cur, known)
    return float(np.count_nonzero(a ^ b)) / a.size


@dataclass
class _State:
    index: int
    board: np.ndarray   # a copy
    known: np.ndarray | None  # a copy
    ink: np.ndarray
    count: int

    @classmethod
    def of(cls, index: int, board: np.ndarray, known: np.ndarray | None, ink: np.ndarray) -> _State:
        return cls(index, board.copy(), None if known is None else known.copy(), ink,
                   int(np.count_nonzero(ink)))


def _states(
    states: Iterable[tuple[int, np.ndarray] | tuple[int, np.ndarray, np.ndarray | None]],
) -> Iterator[tuple[int, np.ndarray, np.ndarray | None]]:
    for item in states:
        if len(item) == 3:
            yield item  # type: ignore[misc]
        else:
            index, board = item  # type: ignore[misc]
            yield index, board, None


def select_keyframes(
    states: Iterable[tuple[int, np.ndarray] | tuple[int, np.ndarray, np.ndarray | None]],
    threshold: float = 0.02,
) -> list[tuple[int, np.ndarray]]:
    """Return (frame_index, board) for each distinct board state.

    `states` yields (frame_index, board) or (frame_index, board, known); `board` may
    be None before the first update. The boards in `states` are mutated by the
    accumulator: the returned boards are copies.
    """
    return [(index, board) for index, board, _ in select_keyframes_known(states, threshold)]


def select_keyframes_known(
    states: Iterable[tuple[int, np.ndarray] | tuple[int, np.ndarray, np.ndarray | None]],
    threshold: float = 0.02,
) -> list[tuple[int, np.ndarray, np.ndarray | None]]:
    """Same as select_keyframes, with a copy of each keyframe's `known` map (or None)."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    keyframes: list[tuple[int, np.ndarray, np.ndarray | None]] = []
    last_ink: np.ndarray | None = None   # ink of the last emitted keyframe
    kept: _State | None = None           # most complete state since that keyframe
    erasing = False                      # after an erasure, until the board fills again

    def emit(state: _State) -> None:
        nonlocal last_ink
        if state.count == 0:
            return
        if last_ink is not None and np.count_nonzero(last_ink ^ state.ink) / state.ink.size <= threshold:
            return
        keyframes.append((state.index, state.board, state.known))
        last_ink = state.ink

    for index, board, known in _states(states):
        if board is None:
            continue
        ink = ink_map(board, known)
        count = int(np.count_nonzero(ink))
        if kept is None or kept.ink.shape != ink.shape:
            if kept is not None:
                emit(kept)
            kept = _State.of(index, board, known, ink)
            continue
        if erasing:
            # Follow the board down while the erasure goes on, so the next keyframe
            # starts from the cleaned board; writing again ends the erasure.
            erasing = count <= kept.count
            kept = _State.of(index, board, known, ink)
            continue
        gone = np.count_nonzero(kept.ink & ~ink)
        lost = gone / kept.count if kept.count else 0.0
        if lost >= ERASED and gone / ink.size > threshold / 2:
            # Erasure: the kept state was the fullest board, keep it. Erasing is
            # gradual, so `lost` is measured against the fullest state, not the
            # previous one.
            emit(kept)
            kept = _State.of(index, board, known, ink)
            erasing = True
        elif count >= kept.count and lost <= CONTINUES:
            # Same board with (more) writing: this state replaces the kept one.
            kept = _State.of(index, board, known, ink)
        elif count > kept.count * (1 + CONTINUES):
            # Some ink gone but clearly more gained (mask leftovers that cleared
            # while the instructor wrote): still the fuller board.
            kept = _State.of(index, board, known, ink)
        # Otherwise (a little ink gone, nothing gained): mask leftovers or an
        # erasure that has just started; keep the fuller state.
    if kept is not None:
        emit(kept)
    return keyframes
