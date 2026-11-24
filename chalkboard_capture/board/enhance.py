"""Stage 2 - illumination normalization and stroke extraction.

Owner: board / illumination

Output convention: always dark strokes on a white background, gray (H, W) in [0, 1].
"""

from __future__ import annotations

import numpy as np

from chalkboard_capture.core import color, components, filters, histogram, morphology

# Connected stroke regions smaller than this are treated as noise when binarizing:
# at least _MIN_STROKE_AREA pixels, or this fraction of the image if larger.
_MIN_STROKE_AREA = 4
_MIN_STROKE_AREA_RATIO = 5e-6
# Hysteresis seeds are pixels darker than Otsu + this margin. Without the margin a
# faint letter standing alone (no dark pixel, nothing to connect to) is dropped;
# smudges are mostly removed by the local test (radius, c), not by the seeds.
_SEED_MARGIN = 0.1
# Adaptive-threshold radius used by enhance_board: one pixel of radius per this many
# pixels of the long side (7 at 1280 px, 23 at 4608 px), never below 7.
_PIXELS_PER_RADIUS = 200
# Defaults of adaptive_threshold (radius=7, c=0.05) and _SEED_MARGIN were chosen on
# the LectureMath ground-truth binaries (1280-1920 px frames): F1 0.474 -> 0.597 vs
# radius=15, c=0.03, no margin.


def strokes_are_bright(gray: np.ndarray, radius: int = 7, mask: np.ndarray | None = None) -> bool:
    """True if the thin strokes are brighter than their surroundings (chalk), False if darker.

    High-pass: subtracting the local mean (window 2 radius + 1) removes the board color
    and the lighting, and leaves the strokes as strong positive or negative peaks; the
    two extreme tails (0.5 % each) are compared. `mask` limits the test to a region.
    Shared by is_chalkboard and the board detection (rectify._is_board).
    """
    detail = gray - filters.box_mean(gray, radius)
    if mask is not None:
        detail = detail[mask]
    dark_tail, bright_tail = np.percentile(detail, [0.5, 99.5])
    return bool(bright_tail > -dark_tail)


def is_chalkboard(img: np.ndarray) -> bool:
    """True if the board is dark (chalkboard), False if bright (whiteboard). Gray or RGB.

    Only the sampled pixels are converted to gray, so a full-size RGB photo costs
    about as much as a 1000-pixel one.
    """
    # Decide from the stroke polarity rather than the board brightness: a green or
    # gray chalkboard can be as bright as a whiteboard, but chalk is always
    # brighter than its board and marker always darker.
    # Use the central half of the image, where the board usually is, subsampled
    # to about 1000 pixels on the long side for speed.
    height, width = img.shape[:2]
    center = img[height // 4: height - height // 4, width // 4: width - width // 4]
    step = max(1, max(center.shape[:2]) // 1000)
    center = color.rgb_to_gray(center[::step, ::step]).astype(np.float32, copy=False)
    return strokes_are_bright(center, 7)


def _odd(value: float) -> int:
    """Nearest odd integer >= 1."""
    return max(1, 2 * int(round((value - 1) / 2)) + 1)


def _upsample_bilinear(small: np.ndarray, factor: int, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a block-averaged image back to `shape` (pixel-center aligned)."""
    def coords(n_out: int, n_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Output pixel i has its center at (i + 0.5) / factor - 0.5 in the small grid.
        pos = np.clip((np.arange(n_out) + 0.5) / factor - 0.5, 0, n_in - 1)
        low = np.floor(pos).astype(np.int64)
        high = np.minimum(low + 1, n_in - 1)
        return low, high, (pos - low).astype(np.float32)

    y0, y1, wy = coords(shape[0], small.shape[0])
    x0, x1, wx = coords(shape[1], small.shape[1])
    # Interpolate along x on the two neighbor rows, then along y.
    top = small[y0][:, x0] * (1 - wx) + small[y0][:, x1] * wx
    bottom = small[y1][:, x0] * (1 - wx) + small[y1][:, x1] * wx
    return (top * (1 - wy)[:, None] + bottom * wy[:, None]).astype(np.float32)


def _hysteresis(weak: np.ndarray, strong: np.ndarray) -> np.ndarray:
    """Keep the connected components of `weak` that contain at least one `strong` pixel."""
    labels, count = components.label(weak)
    keep = np.zeros(count + 1, dtype=bool)
    keep[labels[strong & weak]] = True
    keep[0] = False  # label 0 is the background
    return keep[labels]


def estimate_background(gray: np.ndarray, size: int = 21, sigma: float = 25.0) -> np.ndarray:
    """Illumination L: closing (removes dark strokes thinner than `size`) then Gaussian blur."""
    if size < 1 or sigma <= 0:
        raise ValueError("size must be >= 1 and sigma > 0")
    # Illumination varies slowly, so it is estimated on a reduced image: a sigma=25
    # blur at full resolution takes seconds on a photo, and is almost free here.
    # `size` and `sigma` stay in full-resolution pixels; the factor keeps the
    # closing at least 3 pixels wide on the small image.
    factor = max(1, min(int(sigma // 4), size // 3))
    small = filters.downsample_mean(gray.astype(np.float32, copy=False), factor)
    # Closing = dilate then erode: the max filter erases dark strokes thinner than
    # the element, the min filter restores the size of the bright regions.
    small = morphology.closing(small, _odd(size / factor))
    small = filters.gaussian_blur(small, sigma / factor)
    return _upsample_bilinear(small, factor, gray.shape)


def normalize_illumination(gray: np.ndarray, size: int = 21, sigma: float = 25.0) -> np.ndarray:
    """gray / L, clipped to [0, 1]: flat background close to 1, strokes darker."""
    background = estimate_background(gray, size, sigma)
    # image = illumination x reflectance, so dividing by the illumination leaves
    # the reflectance. The floor avoids dividing by ~0 in black regions.
    return np.clip(gray / np.maximum(background, 1e-3), 0, 1).astype(np.float32)


def adaptive_threshold(gray: np.ndarray, radius: int = 7, c: float = 0.05) -> np.ndarray:
    """Bool stroke mask: pixel < local mean (box_mean) - c."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    # A global threshold fails under uneven lighting; comparing each pixel with
    # the mean of its own (2r+1)^2 neighborhood adapts to the local brightness.
    # The margin `c` keeps flat background noise (pixel ~ mean) out of the mask.
    local_mean = filters.box_mean(gray, radius)
    return gray < local_mean - c


def enhance_board(img: np.ndarray, chalkboard: bool | None = None, binarize: bool = False) -> np.ndarray:
    """Full Stage 2 enhancement of a board image (RGB or gray).

    Steps: gray -> invert if chalkboard (auto-detected when None) -> normalize illumination
    -> contrast stretch -> optionally adaptive threshold + remove small components.
    """
    gray = color.rgb_to_gray(img).astype(np.float32, copy=False)
    if chalkboard is None:
        chalkboard = is_chalkboard(gray)
    if chalkboard:
        # Bright chalk on a dark board -> dark ink on a bright board, so every
        # following step only has to handle one polarity.
        gray = color.invert(gray)

    flat = normalize_illumination(gray)
    # The darkest 1 % (strokes) -> 0 and the brightest 1 % (board) -> 1.
    out = histogram.stretch(flat)
    if not binarize:
        return out

    # The local test alone also fires on smudges and chalk dust, which are slightly
    # darker than their surroundings. After illumination normalization the board
    # is flat, so a global Otsu threshold becomes meaningful again and gives the
    # pixels that are surely ink. Otsu alone drops faint strokes (colored chalk,
    # light writing), so it is only used as seeds: hysteresis keeps every locally
    # dark region that contains at least one seed.
    # The window must be wider than a stroke, or the inside of a thick stroke looks
    # like its own neighborhood and only the outline is kept. Strokes get thicker
    # with the resolution, so the radius scales with the image: 7 at 1280 px.
    radius = max(7, round(max(out.shape) / _PIXELS_PER_RADIUS))
    candidates = adaptive_threshold(out, radius)
    seeds = candidates & (out < histogram.otsu_threshold(out) + _SEED_MARGIN)
    strokes = _hysteresis(candidates, seeds)
    # Isolated specks (chalk dust, sensor noise) are smaller than any real stroke.
    # The limit scales with the image so it means the same at every resolution.
    min_area = max(_MIN_STROKE_AREA, int(_MIN_STROKE_AREA_RATIO * strokes.size))
    strokes = components.remove_small(strokes, min_area)
    # Output convention: dark strokes on a white background.
    return np.where(strokes, 0.0, 1.0).astype(np.float32)
