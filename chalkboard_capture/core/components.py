"""Connected-component labeling on bool masks.

Owner: instructor mask

`label` is the only function to implement (two-pass with union-find, or BFS).
Pure Python is slow on full-resolution masks: downscale the mask first if needed.
"""

from __future__ import annotations

import numpy as np


def label(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Label the True regions of `mask`.

    Returns (labels, n): labels is int32 (H, W), 0 = background, components are 1..n.
    connectivity is 4 or 8.
    """
    raise NotImplementedError


def areas(labels: np.ndarray, n: int) -> np.ndarray:
    """Pixel count of each label, array of length n + 1 (index 0 = background)."""
    return np.bincount(labels.ravel(), minlength=n + 1)


def remove_small(mask: np.ndarray, min_area: int, connectivity: int = 8) -> np.ndarray:
    """Remove the components smaller than `min_area` pixels."""
    labels, n = label(mask, connectivity)
    keep = areas(labels, n) >= min_area
    keep[0] = False
    return keep[labels]


def keep_largest(mask: np.ndarray, connectivity: int = 8) -> np.ndarray:
    """Keep only the largest component."""
    labels, n = label(mask, connectivity)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    a = areas(labels, n)
    a[0] = 0
    return labels == int(np.argmax(a))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill the background regions that do not touch the image border."""
    labels, _ = label(~mask, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    holes = (labels > 0) & ~np.isin(labels, border)
    return mask | holes
