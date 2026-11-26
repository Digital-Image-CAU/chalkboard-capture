"""Perspective geometry. Points are (x, y) float arrays.

Owner: board / illumination (board detection comes later in Stage 2)
"""

from __future__ import annotations

import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left. Shape (4, 2)."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f"expected 4 points of shape (4, 2), got {pts.shape}")
    # Sort by angle around the centroid. With y pointing down, increasing angle
    # goes clockwise on screen: right -> bottom -> left -> top. This works for any
    # convex quadrilateral, even one rotated by 45 degrees, where the usual
    # "smallest x + y is top-left" trick alone can pick the same point twice.
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    # Start the cycle at the top-left corner: the one closest to the image origin.
    start = np.argmin(clockwise.sum(axis=1))
    return np.roll(clockwise, -start, axis=0)


def _normalization(pts: np.ndarray) -> np.ndarray:
    """Similarity T moving the centroid to 0 and the mean distance to it to sqrt(2)."""
    center = pts.mean(axis=0)
    mean_dist = np.sqrt(((pts - center) ** 2).sum(axis=1)).mean()
    if mean_dist == 0:
        raise ValueError("all points are identical")
    s = np.sqrt(2) / mean_dist
    return np.array([[s, 0, -s * center[0]],
                     [0, s, -s * center[1]],
                     [0, 0, 1]])


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 2) points with H: homogeneous coordinates, then divide by w."""
    pts = np.asarray(pts, dtype=np.float64)
    mapped = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return mapped[:, :2] / mapped[:, 2:3]


def find_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 homography H mapping src -> dst (4+ point pairs, DLT with SVD), H[2, 2] = 1."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("src and dst must both be (N, 2) with N >= 4")
    # Hartley normalization: pixel coordinates (~1000) and 1 sit in the same matrix,
    # which makes the SVD badly conditioned. Solving on centered, unit-scale points
    # and undoing the scaling afterwards is much more accurate.
    t_src, t_dst = _normalization(src), _normalization(dst)
    s = apply_homography(t_src, src)
    d = apply_homography(t_dst, dst)
    # Each pair (x, y) -> (u, v) gives two linear equations in the 9 entries h of H,
    # from u = (h0 x + h1 y + h2) / (h6 x + h7 y + h8) and the same for v:
    #   [-x, -y, -1,  0,  0,  0, u x, u y, u] . h = 0
    #   [ 0,  0,  0, -x, -y, -1, v x, v y, v] . h = 0
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    rows_u = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u])
    rows_v = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v])
    a = np.vstack([rows_u, rows_v])
    # h is defined up to scale: take the unit vector minimizing |A h|, i.e. the right
    # singular vector of the smallest singular value (exact solution for 4 points,
    # least squares for more).
    h = np.linalg.svd(a)[2][-1]
    h_norm = h.reshape(3, 3)
    # A valid homography is invertible. With 3 collinear points among 4, or all
    # points on one line, the best h is (close to) singular: no board quad there.
    # h has unit norm and the points are normalized, so this limit is scale-free.
    if abs(np.linalg.det(h_norm)) < 1e-8:
        raise ValueError("degenerate points (3 or more are collinear)")
    H = np.linalg.inv(t_dst) @ h_norm @ t_src
    if abs(H[2, 2]) < 1e-12:
        raise ValueError("H[2, 2] is 0: cannot normalize (src origin maps to infinity)")
    return H / H[2, 2]


def warp_perspective(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp `img` with H into an output of size (width, height).

    Inverse mapping: for each output pixel, apply H^-1 and sample the input bilinearly.
    """
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("size must be positive (width, height)")
    H_inv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    src = np.asarray(img, dtype=np.float32)
    in_h, in_w = src.shape[:2]
    # Forward mapping (push every input pixel to H(p)) leaves holes and overlaps.
    # Inverse mapping asks, for every output pixel, where it comes from, so each
    # output pixel gets exactly one value.
    # One zero pixel around the input: a sample at the very border blends with 0
    # (black), like cv2.warpPerspective with BORDER_CONSTANT.
    pad = [(1, 1), (1, 1)] + [(0, 0)] * (src.ndim - 2)
    padded = np.pad(src, pad)
    out = np.zeros((height, width) + src.shape[2:], np.float32)
    xs = np.arange(width, dtype=np.float64)
    # Rows are done in chunks so the float64 coordinate arrays stay small even for
    # a 4000 x 3000 output (a full-size grid would take ~100 MB per array).
    chunk = max(1, 1_000_000 // width)
    for y_start in range(0, height, chunk):
        ys = np.arange(y_start, min(y_start + chunk, height), dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        # Source position of each output pixel: H^-1 (x, y, 1), divided by w.
        w = H_inv[2, 0] * gx + H_inv[2, 1] * gy + H_inv[2, 2]
        # H is only defined up to scale, so the sign of w is arbitrary (H^-1 of a
        # normalized H can be negative everywhere): only w = 0 (a point at infinity)
        # has no source pixel, as in OpenCV.
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = (H_inv[0, 0] * gx + H_inv[0, 1] * gy + H_inv[0, 2]) / w
            sy = (H_inv[1, 0] * gx + H_inv[1, 1] * gy + H_inv[1, 2]) / w
        # Keep samples whose 2 x 2 neighborhood touches the image (-1 < s < size);
        # the comparisons are False for the inf / nan coming from w = 0.
        inside = (w != 0) & (sx > -1) & (sx < in_w) & (sy > -1) & (sy < in_h)
        sx, sy = sx[inside] + 1, sy[inside] + 1     # +1: coordinates in `padded`
        x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
        fx, fy = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
        if src.ndim == 3:
            fx, fy = fx[:, None], fy[:, None]
        # Bilinear: weighted mean of the 4 neighbors, weights from the fractional part.
        top = padded[y0, x0] * (1 - fx) + padded[y0, x0 + 1] * fx
        bottom = padded[y0 + 1, x0] * (1 - fx) + padded[y0 + 1, x0 + 1] * fx
        out[y_start:y_start + len(ys)][inside] = top * (1 - fy) + bottom * fy
    return out
