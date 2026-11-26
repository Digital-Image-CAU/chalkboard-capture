"""Stage 1 - slide-change detection and keyframe extraction.

Owner: architecture / Stage 1 (later: accumulation and keyframes)

Algorithm
---------
1. Frames are compared on a small grayscale copy (downscaled by `scale`): faster, and
   less sensitive to compression noise.
2. Change score = fraction of pixels whose gray level changed by more than
   `pixel_threshold` since the previous *sampled* frame. On a real recording
   (see experiments/stage1), pen strokes and the cursor stay below 0.2 % between
   two samples 0.5 s apart, while a slide change is above 10 %.
3. A score above `threshold` closes the current segment and starts a new one.
4. Clean-up of the segments, in order:
   - blank segments (black transition frames) are dropped;
   - a segment showing the same slide as the previous kept one is merged into it
     (e.g. the slide before and after a single corrupted frame), even if short;
   - other segments shorter than `min_frames` are dropped (corrupted frames,
     slides skipped quickly).
5. Each remaining segment gives one Slide whose image is its last sampled frame,
   i.e. the slide with all its annotations.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from chalkboard_capture.core.color import rgb_to_gray


@dataclass
class Slide:
    start: int          # index of the first frame of the slide
    end: int            # index of the last frame before the change
    image: np.ndarray   # final annotated state (last complete frame)


def _small_gray(frame: np.ndarray, scale: int) -> np.ndarray:
    return rgb_to_gray(frame[::scale, ::scale])


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two frames (gray, in [0, 1])."""
    return float(np.mean(np.abs(a - b)))


def changed_ratio(a: np.ndarray, b: np.ndarray, pixel_threshold: float = 0.1) -> float:
    """Fraction of pixels whose value changed by more than `pixel_threshold` (gray, in [0, 1])."""
    return float(np.mean(np.abs(a - b) > pixel_threshold))


def annotation_mask(clean: np.ndarray, annotated: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """Bool mask of the annotations: pixels that differ from the first, clean frame."""
    return np.abs(rgb_to_gray(annotated) - rgb_to_gray(clean)) > threshold


@dataclass
class _Segment:
    start: int
    end: int
    image: np.ndarray        # last full-resolution frame
    first_small: np.ndarray  # first downscaled gray frame
    last_small: np.ndarray   # last downscaled gray frame


def _split(
    frames: Iterable[tuple[int, np.ndarray]], threshold: float, pixel_threshold: float, scale: int
) -> list[_Segment]:
    segments: list[_Segment] = []
    cur: _Segment | None = None
    for idx, frame in frames:
        small = _small_gray(frame, scale)
        if cur is None or changed_ratio(cur.last_small, small, pixel_threshold) > threshold:
            cur = _Segment(idx, idx, frame, small, small)
            segments.append(cur)
        else:
            cur.end, cur.image, cur.last_small = idx, frame, small
    return segments


def _clean(
    segments: list[_Segment], threshold: float, pixel_threshold: float, min_frames: int, blank_std: float
) -> list[_Segment]:
    kept: list[_Segment] = []
    for s in segments:
        if float(s.last_small.std()) <= blank_std:
            continue  # blank (black transition)
        if kept and changed_ratio(kept[-1].last_small, s.first_small, pixel_threshold) <= threshold:
            prev = kept[-1]  # same slide as before (e.g. after a glitch): extend it, even if short
            prev.end, prev.image, prev.last_small = s.end, s.image, s.last_small
        elif s.end - s.start + 1 >= min_frames:
            kept.append(s)
        # else: short and new -> glitch frame or slide skipped quickly, dropped
    return kept


def extract_slides(
    frames: Iterable[tuple[int, np.ndarray]],
    threshold: float = 0.03,
    pixel_threshold: float = 0.1,
    min_frames: int = 48,
    scale: int = 4,
    blank_std: float = 0.02,
) -> list[Slide]:
    """Split the recording into slides and keep the last annotated frame of each one.

    frames:          (index, frame) pairs from `io.iter_frames` (use a step, e.g. 0.5 s).
    threshold:       fraction of changed pixels above which the slide changed.
    pixel_threshold: gray-level change for a pixel to count as changed.
    min_frames:      segments shorter than this (in video frames) are dropped; ~2 s.
    scale:           downscaling factor used for the comparisons.
    blank_std:       segments whose image has a smaller standard deviation are blank.
    """
    segments = _split(frames, threshold, pixel_threshold, scale)
    segments = _clean(segments, threshold, pixel_threshold, min_frames, blank_std)
    return [Slide(s.start, s.end, s.image) for s in segments]


def slide_changes(slides: list[Slide]) -> list[int]:
    """Frame index of each slide change (= start of every slide except the first)."""
    return [s.start for s in slides[1:]]
