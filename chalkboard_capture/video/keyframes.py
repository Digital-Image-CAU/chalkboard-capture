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
   state becomes a keyframe, and the current state starts the next one. Once a
   smaller part is gone (STARTED, for at least min_age / 4), the kept state no longer moves: writing over
   the erased part lowers the loss again, but it is a new board, not more of the
   kept one.
4. At the end, the kept state is the last keyframe.

With `min_age`, only ink that was on the board for at least `min_age` frames counts
as erased. Real writing stays for minutes before it is erased; a "ghost" (part of
an instructor the mask missed while they stood still, copied onto the board) only
stays while they stand there, and must not look like an erasure when it goes.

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
STARTED = 0.1            # this fraction gone -> an erasure started: keep the board from before it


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
    min_age: int = 0,
) -> list[tuple[int, np.ndarray]]:
    """Return (frame_index, board) for each distinct board state.

    `states` yields (frame_index, board) or (frame_index, board, known); `board` may
    be None before the first update. The boards in `states` are mutated by the
    accumulator: the returned boards are copies. `min_age` (frames): ink younger than
    this disappearing is not an erasure (see the module docstring).
    """
    return [(index, board) for index, board, _ in select_keyframes_known(states, threshold, min_age)]


def select_keyframes_known(
    states: Iterable[tuple[int, np.ndarray] | tuple[int, np.ndarray, np.ndarray | None]],
    threshold: float = 0.02,
    min_age: int = 0,
) -> list[tuple[int, np.ndarray, np.ndarray | None]]:
    """Same as select_keyframes, with a copy of each keyframe's `known` map (or None)."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if min_age < 0:
        raise ValueError("min_age must be >= 0")
    since: np.ndarray | None = None      # frame index where each ink pixel appeared (-1: no ink)
    lost_age: np.ndarray | None = None   # how long a pixel had ink when it disappeared
    keyframes: list[tuple[int, np.ndarray, np.ndarray | None]] = []
    last_ink: np.ndarray | None = None   # ink of the last emitted keyframe
    kept: _State | None = None           # most complete state since that keyframe
    erasing = False                      # after an erasure, until the board fills again
    started = False                      # part of the kept board was erased since
    above: int | None = None             # first index of the current run with lost >= STARTED
    ref: np.ndarray | None = None        # old writing seen since the last keyframe

    def emit(state: _State, final: bool = False) -> None:
        # The last board of a video is the one students want most: it is only
        # dropped when it is almost exactly the previous keyframe.
        nonlocal last_ink
        if state.count == 0:
            return
        limit = threshold / 4 if final else threshold
        if last_ink is not None and np.count_nonzero(last_ink ^ state.ink) / state.ink.size <= limit:
            return
        keyframes.append((state.index, state.board, state.known))
        last_ink = state.ink

    last = None   # (index, board, known, ink, lost) of the latest state
    for index, board, known in _states(states):
        if board is None:
            continue
        ink = ink_map(board, known)
        count = int(np.count_nonzero(ink))
        if since is None or since.shape != ink.shape:
            since = np.full(ink.shape, -1, np.int64)
            lost_age = np.zeros(ink.shape, np.int64)
        had = since >= 0
        vanished = had & ~ink
        lost_age[vanished] = index - since[vanished]
        lost_age[ink] = 0
        since[vanished] = -1
        since[ink & ~had] = index
        old = ink & (index - since >= min_age)   # writing that has been there long enough
        last = (index, board, known, ink, 0.0)
        if kept is None or kept.ink.shape != ink.shape:
            if kept is not None:
                emit(kept)
            kept, ref = _State.of(index, board, known, ink), old.copy()
            started, above = False, None
            continue
        if erasing:
            # Follow the board down while the erasure goes on, so the next keyframe
            # starts from the cleaned board; writing again ends the erasure.
            erasing = count <= kept.count
            kept, ref = _State.of(index, board, known, ink), old.copy()
            continue
        # `ref`: all the old writing seen since the last keyframe. Erasing is gradual,
        # so the loss is measured against it, not against the previous state.
        ref |= old
        gone = np.count_nonzero(ref & ~ink & (lost_age >= min_age))
        total = np.count_nonzero(ref)
        lost = gone / total if total else 0.0
        last = (index, board, known, ink, lost)
        if lost >= ERASED and gone / ink.size > threshold / 2:
            # Erasure: the kept state is the last board before it started.
            emit(kept)
            kept, ref = _State.of(index, board, known, ink), old.copy()
            erasing, started, above = True, False, None
        elif lost >= STARTED:
            # Part of the board was erased, maybe not enough for ERASED. Writing over
            # the erased part brings the loss down again; that is not the same
            # board as the kept one, so the kept one stays until the next erasure.
            # A ghost leaving can reach STARTED for a moment; an erasure stays.
            above = index if above is None else above
            started = started or index - above >= min_age // 4
        elif lost <= CONTINUES and not started:
            # No old writing lost (more writing, or only a ghost that went away):
            # the latest board is the best picture so far.
            kept = _State.of(index, board, known, ink)
        # Otherwise an erasure may be starting: keep the board from before it.
        if lost < STARTED:
            above = None
    if kept is not None:
        if last is not None and last[0] != kept.index and (last[4] > CONTINUES or started) and not erasing:
            # The video ends during a partial erasure (some old writing gone, maybe
            # new writing): the board before it and the final board both matter.
            emit(kept)
            kept = _State.of(*last[:4])
        emit(kept, final=True)
    return keyframes
