"""Connected-component labeling on bool masks.

Owner: instructor mask

`label` uses two-pass union-find over horizontal True runs. It preserves exact
4/8-connectivity without downscaling, and numbers components in raster order.
"""

from __future__ import annotations

import numpy as np


def label(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Label the True regions of `mask`.

    Returns (labels, n): labels is int32 (H, W), 0 = background, components are 1..n.
    connectivity is 4 or 8.
    """
    if isinstance(connectivity, (bool, np.bool_)) or not isinstance(connectivity, (int, np.integer)):
        raise ValueError("connectivity must be 4 or 8")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if mask.dtype != np.bool_:
        raise TypeError("mask must have bool dtype")

    labels = np.zeros(mask.shape, dtype=np.int32)
    if not mask.any():
        return labels, 0
    if mask.all():
        labels.fill(1)
        return labels, 1
    parents = [0]
    ranks = [0]

    def find(value: int) -> int:
        # Path halving keeps subsequent root lookups short.
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a == b:
            return
        if ranks[a] < ranks[b]:
            a, b = b, a
        parents[b] = a
        if ranks[a] == ranks[b]:
            ranks[a] += 1

    height, width = mask.shape
    # First pass: each horizontal run is already connected. Only compare its
    # interval against overlapping runs in the preceding row, not every pixel.
    previous = []
    edges = np.empty(width + 1, dtype=bool)
    margin = 1 if connectivity == 8 else 0
    for y in range(height):
        row = mask[y]
        edges[0], edges[-1] = row[0], row[-1]
        np.not_equal(row[1:], row[:-1], out=edges[1:-1])
        runs = np.flatnonzero(edges).reshape(-1, 2).tolist()
        current = []
        first_overlap = 0
        for start, end in runs:
            while first_overlap < len(previous) and previous[first_overlap][1] <= start - margin:
                first_overlap += 1
            k = first_overlap
            neighbors = []
            while k < len(previous) and previous[k][0] < end + margin:
                neighbors.append(previous[k][2])
                k += 1
            if not neighbors:
                value = len(parents)
                parents.append(value)
                ranks.append(0)
            else:
                value = neighbors[0]
                for neighbor in neighbors[1:]:
                    union(value, neighbor)
            labels[y, start:end] = value
            current.append((start, end, value))
        previous = current

    # Second pass: resolve equivalences, compact labels, then remap all pixels.
    lookup = np.zeros(len(parents), dtype=np.int32)
    root_labels: dict[int, int] = {}
    for value in range(1, len(parents)):
        root = find(value)
        if root not in root_labels:
            root_labels[root] = len(root_labels) + 1
        lookup[value] = root_labels[root]
    return lookup[labels], len(root_labels)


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
