"""Linear filters.

Owner: board / illumination

Rules:
- every filter keeps the input shape; (H, W) and (H, W, C) are both accepted,
  a color image is filtered channel by channel;
- borders use `pad(..., mode="reflect")` (same as OpenCV BORDER_REFLECT_101);
- no Python loop over pixels: loop over kernel offsets and add shifted slices.
"""

from __future__ import annotations

import numpy as np


def pad(img: np.ndarray, radius: int, mode: str = "reflect") -> np.ndarray:
    """Pad the two spatial axes by `radius` pixels (channels are not padded)."""
    width = [(radius, radius), (radius, radius)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, width, mode=mode)


def integral_image(img: np.ndarray) -> np.ndarray:
    """Summed-area table with a leading row and column of zeros: shape (H+1, W+1[, C]).

    S[y, x] = sum of img[:y, :x]. Use float64 to avoid precision loss on large images.
    """
    height, width = img.shape[:2]
    table = np.zeros((height + 1, width + 1) + img.shape[2:], dtype=np.float64)
    # Cumulative sums along y then x; the zero row/column makes S[0, :] = S[:, 0] = 0.
    np.cumsum(img, axis=0, dtype=np.float64, out=table[1:, 1:])
    np.cumsum(table[1:, 1:], axis=1, out=table[1:, 1:])
    return table


def box_mean(img: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1) x (2r+1) window, O(1) per pixel using the integral image."""
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("radius must be a non-negative integer")
    if radius == 0:
        return img.astype(np.float32, copy=True)

    height, width = img.shape[:2]
    size = 2 * radius + 1
    table = integral_image(pad(img, radius))
    # Output pixel (y, x) is the window padded[y:y+size, x:x+size], i.e. the
    # rectangle between table rows y, y+size and columns x, x+size.
    window_sum = (
        table[size:size + height, size:size + width]
        - table[:height, size:size + width]
        - table[size:size + height, :width]
        + table[:height, :width]
    )
    return (window_sum / (size * size)).astype(np.float32)


def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Normalized 1D Gaussian kernel of length 2r+1. Default radius: int(4 * sigma + 0.5)."""
    raise NotImplementedError


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlate `img` with an odd-sized 2D `kernel` (same output size)."""
    raise NotImplementedError


def separable_filter(img: np.ndarray, k_rows: np.ndarray, k_cols: np.ndarray) -> np.ndarray:
    """Apply 1D kernel `k_cols` along x (each row), then `k_rows` along y (each column)."""
    raise NotImplementedError


def gaussian_blur(img: np.ndarray, sigma: float, radius: int | None = None) -> np.ndarray:
    """Separable Gaussian blur."""
    raise NotImplementedError
