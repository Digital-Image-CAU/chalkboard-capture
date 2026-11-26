"""Stage 3 - instructor mask (classical).

Owner: instructor mask

Mask convention: bool (H, W), True = instructor. Better too big than too small.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from typing import NamedTuple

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


class _BoardState(NamedTuple):
    board: np.ndarray
    valid: np.ndarray
    track: np.ndarray
    anchor: np.ndarray
    visited: np.ndarray


class OfflineInstructorMasker:
    """D2 background adapter for a single immutable, random-access video source.

    ``frame_reader(index)`` must return ``(index, float32 RGB frame)`` using the
    same pixels and native shape as the input stream. I/O belongs to the reader
    (e.g. a wrapper around io.iter_frames), never to the image algorithm.

    Outputs follow range(start, stop, step). Sampling uses the whole source on
    the same step phase, including outside that output range, clipped to +/-
    radius_seconds and the current scene. At most max_samples frames are chosen
    uniformly, always excluding the target. Scene starts are original indices;
    intervals are [start, end). Frame differencing never crosses a scene cut.

    mask_frame(index, frame) validates explicit sequence indices. __call__(frame)
    additionally reads the expected frame and compares pixels for mask_fn
    compatibility. Identical-frame omissions cannot be identified from pixels;
    use explicit indices when strict identity matters. A new video needs a new
    instance. This mutable adapter is for one sequential consumer, not threads.

    Images are resized by NumPy nearest-neighbor indexing to processing_size
    (width, height), default 640x360. Output bool masks are mapped back to native
    shape. Custom processing sizes scale square kernel *radii* by
    min(width/640, height/360), rounded half-up. Ratios/thresholds are unchanged.
    Matching source/processing aspect ratios avoids geometric distortion.

    An LRU retains at most cache_size processed RGB arrays; only the last median
    is cached. No full video or full index array is stored. Stack/median scratch
    requires O(max_samples * processing_pixels) additional memory. Reader-owned
    native buffers and returned native masks are outside the sample-cache bound.
    With no eligible background sample, return all True. Otherwise there is no
    online warmup; even a full sample set does not guarantee an unoccluded board.
    Without scene boundaries, edits and changing writing can contaminate D2.
    """

    _PRESETS = {
        "P1": (0.12, 3, 9, 0.01, 5),
        "P2": (0.12, 1, 15, 0.02, 5),
        "P3": (0.12, 3, 9, 0.01, 5),
    }

    def __init__(
        self,
        frame_reader: Callable[[int], tuple[int, np.ndarray]],
        *,
        fps: float,
        frame_count: int,
        step: int = 5,
        start: int = 0,
        stop: int | None = None,
        preset: str = "P1",
        radius_seconds: float = 10.0,
        max_samples: int = 20,
        cache_size: int = 24,
        processing_size: tuple[int, int] = (640, 360),
        scene_boundaries: Sequence[int] = (),
    ) -> None:
        if not callable(frame_reader):
            raise TypeError("frame_reader must be callable")
        self._fps = self._positive_real("fps", fps)
        self._radius = self._positive_real("radius_seconds", radius_seconds)
        if not np.isfinite(self._fps * self._radius):
            raise ValueError("fps * radius_seconds must be finite")
        self._frame_count = self._integer("frame_count", frame_count, 1)
        self._step = self._integer("step", step, 1)
        self._start = self._integer("start", start, 0)
        self._stop = self._frame_count if stop is None else self._integer("stop", stop, 1)
        if not self._start < self._stop <= self._frame_count:
            raise ValueError("require 0 <= start < stop <= frame_count")
        self._max_samples = self._integer("max_samples", max_samples, 1)
        if self._max_samples > 20:
            raise ValueError("max_samples must be <= 20")
        self._cache_size = self._integer("cache_size", cache_size, 1)
        if not isinstance(preset, str) or preset not in self._PRESETS:
            raise ValueError("preset must be P1, P2 or P3")
        if not isinstance(processing_size, (tuple, list)) or len(processing_size) != 2:
            raise ValueError("processing_size must be (width, height)")
        width = self._integer("processing width", processing_size[0], 1)
        height = self._integer("processing height", processing_size[1], 1)
        self._processing_shape = (height, width)
        self._preset = preset
        threshold, opening, closing, ratio, dilation = self._PRESETS[preset]
        scale = min(width / 640, height / 360)

        def scaled(size: int) -> int:
            return 2 * int(np.floor((size // 2) * scale + 0.5)) + 1

        self._threshold = threshold
        self._cleanup = dict(open_size=scaled(opening), close_size=scaled(closing),
                             min_area_ratio=ratio, dilate_size=scaled(dilation))
        try:
            cuts = tuple(self._integer("scene boundary", value, 0) for value in scene_boundaries)
        except TypeError as error:
            raise ValueError("scene_boundaries must be a sequence of original indices") from error
        if any(a >= b for a, b in zip(cuts, cuts[1:])) or any(c > self._frame_count for c in cuts):
            raise ValueError("scene boundaries must be strictly increasing and within the source")
        self._scenes = (0,) + tuple(c for c in cuts if 0 < c < self._frame_count) + (self._frame_count,)
        self._reader = frame_reader
        self._next = self._start
        self._processed = 0
        self._source_shape: tuple[int, ...] | None = None
        self._prev: np.ndarray | None = None
        self._prev_scene: int | None = None
        self._cache: OrderedDict[int, tuple[tuple[int, ...], np.ndarray]] = OrderedDict()
        self._last_background: np.ndarray | None = None
        self._last_samples: tuple[int, ...] = ()
        self._board_state: _BoardState | None = None

    @staticmethod
    def _integer(name: str, value: int, minimum: int) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        return int(value)

    @staticmethod
    def _positive_real(name: str, value: float) -> float:
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
        return float(value)

    @staticmethod
    def _check_image(frame: np.ndarray, shape: tuple[int, ...] | None) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array")
        if frame.ndim != 3 or frame.shape[-1] != 3 or 0 in frame.shape:
            raise ValueError("frame must have non-empty shape (H, W, 3)")
        if frame.dtype != np.float32:
            raise TypeError("frame must have float32 dtype")
        if not (0 <= float(frame.min()) and float(frame.max()) <= 1):
            raise ValueError("frame must contain finite values in [0, 1]")
        if shape is not None and frame.shape != shape:
            raise ValueError("source frame shape changed; use a new OfflineInstructorMasker")

    @staticmethod
    def _resize(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        height, width = shape
        y = np.arange(height, dtype=np.int64) * array.shape[0] // height
        x = np.arange(width, dtype=np.int64) * array.shape[1] // width
        # Advanced indexing already owns new storage, including at scale 1.
        return array[y[:, None], x[None, :]]

    def _read_native(self, index: int, shape: tuple[int, ...]) -> np.ndarray:
        item = self._reader(index)
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("frame_reader must return (original_index, frame)")
        actual = self._integer("reader index", item[0], 0)
        if actual != index:
            raise ValueError(f"reader returned index {actual}, expected {index}")
        self._check_image(item[1], shape)
        return item[1]

    def _read_processed(self, index: int, shape: tuple[int, ...]) -> np.ndarray:
        if index in self._cache:
            native_shape, frame = self._cache[index]
            if native_shape != shape:
                raise ValueError("cached source shape does not match input")
            self._cache.move_to_end(index)
            return frame
        frame = self._resize(self._read_native(index, shape), self._processing_shape)
        self._store(index, shape, frame)
        return frame

    def _store(self, index: int, shape: tuple[int, ...], frame: np.ndarray) -> None:
        frame.flags.writeable = False
        self._cache[index] = (shape, frame)
        self._cache.move_to_end(index)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _scene(self, index: int) -> int:
        return bisect_right(self._scenes, index) - 1

    @property
    def next_frame_index(self) -> int | None:
        """Expected original index, or None after the configured output range."""
        return self._next if self._next < self._stop else None

    @property
    def processed_count(self) -> int:
        return self._processed

    @property
    def settings(self) -> dict:
        """Effective preset settings at the configured processing resolution."""
        return dict(preset=self._preset, threshold=self._threshold,
                    processing_size=self._processing_shape[::-1], **self._cleanup)

    @property
    def timeline(self) -> dict:
        """Original-source clock and output schedule; stop does not cut scenes."""
        return dict(fps=self._fps, frame_count=self._frame_count, step=self._step,
                    start=self._start, stop=self._stop, sample_phase=self._start % self._step,
                    radius_seconds=self._radius, max_samples=self._max_samples,
                    scene_boundaries=self._scenes)

    @property
    def cache_info(self) -> dict:
        """Owned RGB sample-cache usage; excludes median scratch and reader I/O."""
        return dict(size=len(self._cache), capacity=self._cache_size,
                    bytes=sum(frame.nbytes for _, frame in self._cache.values()),
                    capacity_bytes=self._cache_size * np.prod(self._processing_shape).item() * 3 * 4)

    @property
    def last_sample_indices(self) -> tuple[int, ...]:
        return self._last_samples

    @property
    def last_background(self) -> np.ndarray | None:
        """Copy of last successful processing-resolution background, or None."""
        return None if self._last_background is None else self._last_background.copy()

    def sample_indices(self, frame_index: int) -> tuple[int, ...]:
        """Uniform original indices for D2, without allocating a full-video grid."""
        index = self._integer("frame_index", frame_index, 0)
        if index >= self._frame_count or (index - self._start) % self._step:
            raise ValueError("frame_index must be in the source and on the configured step phase")
        scene = self._scene(index)
        low = max(self._scenes[scene], int(np.ceil(index - self._radius * self._fps)))
        high = min(self._scenes[scene + 1] - 1, int(np.floor(index + self._radius * self._fps)))
        phase = self._start % self._step
        first = phase + max(0, (low - phase + self._step - 1) // self._step) * self._step
        last = phase + (high - phase) // self._step * self._step
        count = (last - first) // self._step  # exclude the target, which is in range
        if count <= 0:
            return ()
        positions = np.rint(np.linspace(0, count - 1, min(count, self._max_samples))).astype(np.int64)
        omitted = (index - first) // self._step
        positions += positions >= omitted
        return tuple(first + int(position) * self._step for position in positions)

    def _refine_board(self, current, previous, baseline, background, anchor, state):
        """Corroborate board observations; use fresh appearance, not a mask timeout."""
        from chalkboard_capture.core import components, morphology

        if state is None:
            board = np.zeros_like(current)
            valid = np.zeros(baseline.shape, bool)
            track = valid
            visited = valid
        else:
            board, valid, track, _, visited = state

        stable = (np.zeros_like(valid) if previous is None else
                  ~difference_mask(current, previous, 0.035))
        at_anchor = ~difference_mask(current, anchor, 0.035)
        different = difference_mask(current, board, 0.07)
        # Large simultaneous changes invalidate temporal evidence (cuts without
        # annotations, exposure steps, a board being pulled across the camera).
        disrupted = previous is not None and np.mean(~stable) > 0.45
        if disrupted:
            valid = np.zeros_like(valid)
            track = valid
            visited = valid
        # New components need P1 evidence of an actual change, not just a
        # discrepancy from a stale median. An already tracked body needs no
        # motion but must continue to disagree with the board.
        search = valid & different & (track | baseline)
        if search.any():
            core = morphology.opening(search, max(3, self._cleanup["open_size"]))
            labels, count = components.label(core)
            supported = components.areas(labels[track | (baseline & ~stable)], count) > 0
            supported[0] = False
            held = clean_mask(supported[labels], **self._cleanup)
        else:
            held = np.zeros_like(valid)
        # Reconstruct only observed deviations. Do not extend a stale bounding
        # box into a region that already looks like the board again.
        visited = visited | held
        returned = visited & valid & ~different & at_anchor
        # At small processing sizes P1's opening scales to identity. Keep
        # isolated one-pixel strokes out of trustworthy board regions only.
        body = morphology.opening(baseline, 3) if self._cleanup["open_size"] == 1 else baseline
        result = (baseline & ~valid) | (body & ~returned) | (held & valid)
        agrees_with_median = ~difference_mask(current, background, 0.035)
        learn = stable & ~held & (at_anchor | (~baseline & agrees_with_median))
        next_board = board.copy()
        np.copyto(next_board, current, where=learn[..., None])
        return result, _BoardState(next_board, valid | learn, held, anchor, visited)

    def mask_frame(self, frame_index: int, frame: np.ndarray) -> np.ndarray:
        """Preferred indexed path; reject omissions/reordering before processing.

        Reader failures do not advance output order or previous-frame state.
        Already validated sample-cache entries may remain after a failed call.
        The caller is responsible for tagging the supplied pixels honestly.
        """
        index = self._integer("frame_index", frame_index, 0)
        if self.next_frame_index is None:
            raise RuntimeError("all configured frames have been processed; use a new instance")
        if index != self._next:
            raise ValueError(f"expected original frame {self._next}, got {index}")
        self._check_image(frame, self._source_shape)
        shape = frame.shape
        current = self._resize(frame, self._processing_shape)
        indices = self.sample_indices(index)
        scene = self._scene(index)
        next_board_state = None
        if indices:
            if indices == self._last_samples and self._last_background is not None:
                background = self._last_background
            else:
                samples = [self._read_processed(i, shape) for i in indices]
                # Cache entries were validated and are immutable. np.stack owns
                # fresh storage: partition it in place, never the cached frames.
                background = _temporal_median(np.stack(samples, axis=0), overwrite_input=True)
            changed = difference_mask(current, background, self._threshold)
            previous = self._prev if self._prev_scene == scene else None
            if self._processed == 0 and index >= self._step and self._scene(index - self._step) == scene:
                previous = self._read_processed(index - self._step, shape)
            if previous is not None:
                changed |= difference_mask(current, previous, self._threshold)
            result = clean_mask(changed, **self._cleanup)
            if self._preset == "P3":
                state = self._board_state if self._prev_scene == scene else None
                # One ordinary scene-end observation, not a clean-board prior.
                # It can corroborate repeated pixels even if D2 ghosts cover
                # them before entry. Never compare across a cut.
                last = self._scenes[scene + 1] - 1
                last -= (last - index) % self._step
                anchor = (state.anchor if state is not None else
                          current if index == last else self._read_processed(last, shape))
                result, next_board_state = self._refine_board(current, previous, result, background, anchor, state)
        else:
            background = None
            result = np.ones(self._processing_shape, dtype=bool)
        result = self._resize(result, shape[:2])
        self._store(index, shape, current)
        self._source_shape = shape
        self._prev = current
        self._prev_scene = scene
        self._board_state = next_board_state
        self._last_samples = indices
        self._last_background = background
        self._next += self._step
        self._processed += 1
        return result

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Pipeline-compatible path; verify pixels against the expected source."""
        if self.next_frame_index is None:
            raise RuntimeError("all configured frames have been processed; use a new instance")
        self._check_image(frame, self._source_shape)
        expected = self._read_native(self._next, frame.shape)
        if not np.array_equal(frame, expected):
            raise ValueError("frame does not match the expected source index; use mask_frame for explicit indices")
        return self.mask_frame(self._next, frame)
