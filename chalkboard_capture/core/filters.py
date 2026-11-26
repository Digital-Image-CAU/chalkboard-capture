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


def downsample_mean(img: np.ndarray, factor: int) -> np.ndarray:
    """Mean over factor x factor blocks: shape (ceil(H / f), ceil(W / f)[, C]).

    The edges are replicated up to a multiple of `factor`, so the last partial blocks
    are kept. Pixel (i, j) of the result covers the full-size block centered at
    ((j + 0.5) * f - 0.5, (i + 0.5) * f - 0.5).
    """
    if isinstance(factor, (bool, np.bool_)) or not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError("factor must be a positive integer")
    height, width = img.shape[:2]
    pad_y, pad_x = -height % factor, -width % factor
    padded = np.pad(img, [(0, pad_y), (0, pad_x)] + [(0, 0)] * (img.ndim - 2), mode="edge")
    rows, cols = padded.shape[0] // factor, padded.shape[1] // factor
    blocks = padded.reshape((rows, factor, cols, factor) + img.shape[2:])
    return blocks.mean(axis=(1, 3), dtype=np.float32)


def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Normalized 1D Gaussian kernel of length 2r+1. Default radius: int(4 * sigma + 0.5)."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite number")
    if radius is None:
        radius = int(4 * sigma + 0.5)
    if radius < 0:
        raise ValueError("radius must be non-negative")
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _check_odd_kernel(kernel: np.ndarray, ndim: int) -> np.ndarray:
    """Return `kernel` as float64 after checking it has `ndim` axes of odd length."""
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != ndim or any(n % 2 == 0 for n in kernel.shape):
        raise ValueError(f"kernel must be {ndim}D with odd sizes, got shape {kernel.shape}")
    return kernel


def _correlate1d(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Correlate along one spatial axis (0 = y, 1 = x) with reflect padding, float64 result."""
    radius = len(kernel) // 2
    width = [(0, 0)] * img.ndim
    width[axis] = (radius, radius)
    padded = np.pad(img, width, mode="reflect")
    length = img.shape[axis]
    window = [slice(None)] * img.ndim
    out = np.zeros(img.shape, dtype=np.float64)
    # Loop over kernel taps only: each tap adds one shifted slice (a view, no copy).
    for offset, weight in enumerate(kernel):
        if weight != 0:
            window[axis] = slice(offset, offset + length)
            out += weight * padded[tuple(window)]
    return out


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlate `img` with an odd-sized 2D `kernel` (same output size)."""
    kernel = _check_odd_kernel(kernel, 2)
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    height, width = img.shape[:2]
    padded = np.pad(img, [(ry, ry), (rx, rx)] + [(0, 0)] * (img.ndim - 2), mode="reflect")
    out = np.zeros(img.shape, dtype=np.float64)
    # Correlation, not convolution: kernel[i, j] weighs padded[y + i, x + j].
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j] != 0:
                out += kernel[i, j] * padded[i:i + height, j:j + width]
    return out.astype(np.float32)


def separable_filter(img: np.ndarray, k_rows: np.ndarray, k_cols: np.ndarray) -> np.ndarray:
    """Apply 1D kernel `k_cols` along x (each row), then `k_rows` along y (each column)."""
    k_rows = _check_odd_kernel(k_rows, 1)
    k_cols = _check_odd_kernel(k_cols, 1)
    # Equivalent to convolve2d with np.outer(k_rows, k_cols), but O(len(k)) per pixel.
    horizontal = _correlate1d(img, k_cols, axis=1)
    return _correlate1d(horizontal, k_rows, axis=0).astype(np.float32)


def gaussian_blur(img: np.ndarray, sigma: float, radius: int | None = None) -> np.ndarray:
    """Separable Gaussian blur."""
    kernel = gaussian_kernel1d(sigma, radius)
    return separable_filter(img, kernel, kernel)
