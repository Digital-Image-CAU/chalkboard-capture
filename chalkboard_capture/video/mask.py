"""Stage 3 - instructor mask (classical).

Owner: instructor mask

Mask convention: bool (H, W), True = instructor. Better too big than too small.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def _temporal_median(frames: np.ndarray, *, overwrite_input: bool = False) -> np.ndarray:
    """Shared median operation; in-place use is only for an owned temporary stack."""
    return np.median(frames, axis=0, overwrite_input=overwrite_input).astype(np.float32, copy=False)


def median_background(frames: np.ndarray) -> np.ndarray:
    """Temporal median of a stack (N, H, W, C) -> (H, W, C)."""
    if not isinstance(frames, np.ndarray):
        raise TypeError("frames must be a NumPy array")
    if frames.ndim != 4 or frames.shape[-1] != 3 or 0 in frames.shape:
        raise ValueError("frames must have non-empty shape (N, H, W, 3)")
    if not np.issubdtype(frames.dtype, np.floating):
        raise TypeError("frames must have a floating-point dtype")
    if not (0 <= float(frames.min()) and float(frames.max()) <= 1):
        raise ValueError("frames must contain finite values in [0, 1]")

    # Course approval for np.median is pending. Keep overwrite_input=False
    # to protect the caller's stack; avoid an additional copy when already float32.
    return _temporal_median(frames)


def difference_mask(a: np.ndarray, b: np.ndarray, threshold: float = 0.12) -> np.ndarray:
    """Max over channels of |a - b| > threshold."""
    for image in (a, b):
        if not isinstance(image, np.ndarray):
            raise TypeError("images must be NumPy arrays")
        if image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
            raise ValueError("images must have non-empty shape (H, W, 3)")
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError("images must have a floating-point dtype")
        if not (0 <= float(image.min()) and float(image.max()) <= 1):
            raise ValueError("images must contain finite values in [0, 1]")
    if a.shape != b.shape:
        raise ValueError("images must have the same shape")
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be a finite real number in [0, 1]")

    # Two grayscale work arrays instead of an RGB difference plus a reduction.
    # Channel slices use identical subtraction/absolute/max semantics.
    difference = np.subtract(a[..., 0], b[..., 0])
    np.abs(difference, out=difference)
    scratch = np.empty_like(difference)
    for channel in (1, 2):
        np.subtract(a[..., channel], b[..., channel], out=scratch)
        np.abs(scratch, out=scratch)
        np.maximum(difference, scratch, out=difference)
    return difference > threshold


def clean_mask(
    mask: np.ndarray,
    open_size: int = 5,
    close_size: int = 25,
    min_area_ratio: float = 0.01,
    dilate_size: int = 15,
) -> np.ndarray:
    """opening (removes strokes/noise) -> closing (fills body) -> remove small
    components -> fill holes -> safety dilation."""
    from chalkboard_capture.core import components, morphology

    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")
    if mask.ndim != 2 or 0 in mask.shape:
        raise ValueError("mask must have non-empty shape (H, W)")
    if mask.dtype != np.bool_:
        raise TypeError("mask must have bool dtype")
    for name, size in (("open_size", open_size), ("close_size", close_size), ("dilate_size", dilate_size)):
        if (
            isinstance(size, (bool, np.bool_))
            or not isinstance(size, (int, np.integer))
            or size < 1
            or size % 2 == 0
        ):
            raise ValueError(f"{name} must be a positive odd integer")
    if (
        isinstance(min_area_ratio, (bool, np.bool_))
        or not isinstance(min_area_ratio, (int, float, np.integer, np.floating))
        or not 0 <= min_area_ratio <= 1
    ):
        raise ValueError("min_area_ratio must be a finite real number in [0, 1]")

    # Round up so every retained component meets the requested area ratio.
    min_area = max(1, int(np.ceil(mask.size * min_area_ratio)))
    result = morphology.opening(mask, open_size)
    result = morphology.closing(result, close_size)
    result = components.remove_small(result, min_area)
    result = components.fill_holes(result)
    return morphology.dilate(result, dilate_size)


class InstructorMasker:
    """Stateful mask function: call it on each frame, get the instructor mask.

    Keeps the last `window` sampled frames to build the median background,
    and combines background difference with frame difference.
    """

    def __init__(self, window: int = 30, sample_every: int = 10, threshold: float = 0.12):
        for name, value in (("window", window), ("sample_every", sample_every)):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, float, np.integer, np.floating))
            or not 0 <= threshold <= 1
        ):
            raise ValueError("threshold must be a finite real number in [0, 1]")
        self.window = window
        self.sample_every = sample_every
        self.threshold = threshold
        self._buffer: deque[np.ndarray] = deque(maxlen=int(window))
        self._prev: np.ndarray | None = None
        self._count = 0
        self._background: np.ndarray | None = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Mask a frame using only earlier observations.

        Sample calls 1, 1 + sample_every, ... (counting successful calls).
        Return all True until a full window has been collected; normal detection
        starts on the following call. Update the cached background after masking
        so the current frame cannot participate in its own background comparison.
        A full window is a readiness heuristic, not a guarantee of a clean board.
        """
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array")
        if frame.ndim != 3 or frame.shape[-1] != 3 or 0 in frame.shape:
            raise ValueError("frame must have non-empty shape (H, W, 3)")
        if frame.dtype != np.float32:
            raise TypeError("frame must have float32 dtype")
        if not (0 <= float(frame.min()) and float(frame.max()) <= 1):
            raise ValueError("frame must contain finite values in [0, 1]")
        if self._prev is not None and frame.shape != self._prev.shape:
            raise ValueError("frame shape must remain unchanged; use a new InstructorMasker")

        if self._background is None:
            result = np.ones(frame.shape[:2], dtype=bool)
        else:
            changed = difference_mask(frame, self._background, self.threshold)
            if self._prev is not None:
                changed |= difference_mask(frame, self._prev, self.threshold)
            result = clean_mask(changed)

        # Own one snapshot per call. Sampled snapshots can safely be shared by
        # _prev and _buffer because neither is modified internally.
        snapshot = frame.copy()
        buffer = self._buffer
        background = self._background
        if self._count % self.sample_every == 0:
            buffer = deque(self._buffer, maxlen=int(self.window))
            buffer.append(snapshot)
            if len(buffer) == self.window:
                background = median_background(np.stack(buffer, axis=0))

        # Commit only after all validation and processing have succeeded.
        self._buffer = buffer
        self._background = background
        self._prev = snapshot
        self._count += 1
        return result
