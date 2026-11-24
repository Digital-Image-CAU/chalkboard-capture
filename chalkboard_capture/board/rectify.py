"""Stage 2 - board detection and perspective correction.

Owner: board / illumination (after enhancement works)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from chalkboard_capture.board import enhance
from chalkboard_capture.core import color, components, filters, geometry, morphology

# Detection runs on a copy reduced to about this many pixels on the long side.
_DETECT_LONG_SIDE = 400
# A pixel is "flat" when the color gradient of the smoothed image is below one of
# these values; several are tried because lighting and board texture vary.
_FLAT_THRESHOLDS = (0.006, 0.01, 0.015, 0.02, 0.03)
# The board quad must cover this fraction of the image at least.
_MIN_BOARD_AREA = 0.05
# Region area / quad area: the region must really be a quadrilateral.
_FILL_RANGE = (0.88, 1.08)
# Corners closer than this fraction of the long side to the image border mean the
# board is probably cut by the frame: its true corners are unknown.
_BORDER_MARGIN = 0.01
# Beyond each side, the fraction of pixels with the board color (distance < tol)
# above which the board is considered to continue (multi-panel boards).
_CONTINUE_COLOR_TOL = 0.1
_CONTINUE_MAX = 0.3


def _downsample_color(img: np.ndarray, factor: int) -> np.ndarray:
    """Block mean over factor x factor blocks (the last partial blocks are dropped)."""
    height, width = img.shape[0] // factor * factor, img.shape[1] // factor * factor
    channels = img.shape[2] if img.ndim == 3 else 1
    blocks = img[:height, :width].reshape(height // factor, factor, width // factor, factor, channels)
    return blocks.mean(axis=(1, 3), dtype=np.float32)


def _smooth(small: np.ndarray) -> np.ndarray:
    """Erase strokes and texture, keep large uniform areas and their edges."""
    out = np.empty_like(small)
    for c in range(small.shape[2]):
        # Opening removes thin bright strokes (chalk), closing thin dark ones
        # (marker); what is left is the board surface and the large edges.
        channel = morphology.closing(morphology.opening(small[..., c], 5), 5)
        out[..., c] = filters.gaussian_blur(channel, 1.0)
    return out


def _color_gradient(smooth: np.ndarray) -> np.ndarray:
    """Largest of the horizontal / vertical color differences (central, RGB distance)."""
    gx = np.zeros(smooth.shape[:2], np.float32)
    gy = np.zeros(smooth.shape[:2], np.float32)
    gx[:, 1:-1] = np.sqrt(((smooth[:, 2:] - smooth[:, :-2]) ** 2).sum(axis=-1)) / 2
    gy[1:-1] = np.sqrt(((smooth[2:] - smooth[:-2]) ** 2).sum(axis=-1)) / 2
    return np.maximum(gx, gy)


def _candidate_regions(flat: np.ndarray, smooth: np.ndarray) -> list[np.ndarray]:
    """Large flat regions that may be the board, as bool masks."""
    labels, count = components.label(flat, connectivity=4)
    areas = components.areas(labels, count)
    areas[0] = 0
    size = flat.size
    big = [k for k in np.argsort(areas)[::-1][:8] if areas[k] >= 0.01 * size]
    colors = {k: np.median(smooth[labels == k], axis=0) for k in big}
    candidates = []
    for k in big:
        if areas[k] < 0.04 * size:
            continue
        # 1. The region itself, merged with same-colored regions across thin bars:
        #    a board split in panels by a frame bar is still one board.
        same = [j for j in big if np.linalg.norm(colors[j] - colors[k]) < 0.06]
        merged = morphology.closing(np.isin(labels, same), 9)
        merged_labels, _ = components.label(merged, connectivity=4)
        seed = merged_labels[labels == k][0]
        candidates.append(merged_labels == seed)
        # 2. Holes of the region: a board covered with writing is not flat itself,
        #    but it is a hole in the flat wall around it.
        region = labels == k
        holes = components.fill_holes(region) & ~region
        hole_labels, hole_count = components.label(holes, connectivity=4)
        hole_areas = components.areas(hole_labels, hole_count)
        hole_areas[0] = 0
        candidates += [hole_labels == j for j in np.flatnonzero(hole_areas >= 0.04 * size)]
    return candidates


def _fit_quad(region: np.ndarray) -> np.ndarray | None:
    """Quadrilateral (TL, TR, BR, BL) fitted to the outline of a region, or None."""
    outline = region & ~morphology.erode(region, 3)
    ys, xs = np.nonzero(outline)
    if len(xs) < 40:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    # Rough corners: extreme points along the two diagonals.
    s, d = pts.sum(axis=1), pts[:, 0] - pts[:, 1]
    rough = pts[[s.argmin(), d.argmax(), s.argmax(), d.argmin()]]
    # Refine each side with a line through its outline points. Corners themselves
    # are often rounded, shadowed or hidden, so only the middle 70 % of each side is
    # used, and the corners are recomputed as intersections of adjacent lines.
    lines = []
    for k in range(4):
        p, q = rough[k], rough[(k + 1) % 4]
        length = np.linalg.norm(q - p)
        if length < 5:
            return None
        along = (q - p) / length
        normal = np.array([-along[1], along[0]])
        t, dist = (pts - p) @ along, np.abs((pts - p) @ normal)
        side = pts[(t > 0.15 * length) & (t < 0.85 * length) & (dist < 0.05 * length + 3)]
        if len(side) < 10:
            return None
        for _ in range(3):
            # Total least squares (SVD), then drop the outliers (writing touching the
            # edge, a sponge on the ledge) and fit again.
            center = side.mean(axis=0)
            line_normal = np.linalg.svd(side - center)[2][-1]
            residual = np.abs((side - center) @ line_normal)
            side = side[residual <= max(1.5, 2 * np.median(residual))]
        lines.append((line_normal, line_normal @ center))
    corners = []
    for k in range(4):
        (n1, c1), (n2, c2) = lines[k - 1], lines[k]
        a = np.array([n1, n2])
        if abs(np.linalg.det(a)) < 1e-3:
            return None                     # parallel adjacent sides: not a quad
        corners.append(np.linalg.solve(a, [c1, c2]))
    return np.array(corners)


def _signed_area(quad: np.ndarray) -> float:
    """Shoelace formula; positive for clockwise order on screen (y down)."""
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _is_convex(quad: np.ndarray) -> bool:
    """True if the 4 corners always turn the same way (no crossing, no dent)."""
    edges = np.roll(quad, -1, axis=0) - quad
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    return bool(np.all(turns > 0) or np.all(turns < 0))


def _quad_mask(quad: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Pixels inside a convex clockwise quad: on the inner side of all 4 edges."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    inside = np.ones(shape, bool)
    for k in range(4):
        p, q = quad[k], quad[(k + 1) % 4]
        inside &= (q[0] - p[0]) * (yy - p[1]) - (q[1] - p[1]) * (xx - p[0]) >= 0
    return inside


def _board_continues(quad: np.ndarray, smooth: np.ndarray, board_color: np.ndarray) -> bool:
    """True if, beyond a side, the board color goes on (or the side is at the image border)."""
    height, width = smooth.shape[:2]
    center = quad.mean(axis=0)
    t = np.linspace(0.2, 0.8, 15)[:, None, None]
    dist = (np.linspace(0.01, 0.04, 5) * max(height, width))[None, :, None]
    for k in range(4):
        p, q = quad[k], quad[(k + 1) % 4]
        along = (q - p) / np.linalg.norm(q - p)
        outward = np.array([-along[1], along[0]])
        if ((p + q) / 2 - center) @ outward < 0:
            outward = -outward
        # A band of sample points just outside the middle part of the side.
        band = (p + (q - p) * t + outward * dist).reshape(-1, 2)
        ok = (band[:, 0] >= 0) & (band[:, 0] < width) & (band[:, 1] >= 0) & (band[:, 1] < height)
        if ok.mean() < 0.3:
            return True                     # nothing to see beyond: the board may go on
        band = band[ok].astype(np.int64)
        colors = smooth[band[:, 1], band[:, 0]]
        similar = np.sqrt(((colors - board_color) ** 2).sum(axis=-1)) < _CONTINUE_COLOR_TOL
        if similar.mean() > _CONTINUE_MAX:
            return True
    return False


def _is_board(quad: np.ndarray | None, region: np.ndarray, smooth: np.ndarray,
              gray: np.ndarray, chalkboard: bool) -> bool:
    """All the checks a candidate quad must pass; when unsure, reject."""
    height, width = region.shape
    if quad is None or not _is_convex(quad):
        return False
    margin = _BORDER_MARGIN * max(height, width)
    if (quad[:, 0].min() < margin or quad[:, 0].max() > width - 1 - margin
            or quad[:, 1].min() < margin or quad[:, 1].max() > height - 1 - margin):
        return False
    area = abs(_signed_area(quad))
    if area < _MIN_BOARD_AREA * region.size:
        return False
    if not _FILL_RANGE[0] < region.sum() / area < _FILL_RANGE[1]:
        return False
    inside = _quad_mask(quad, region.shape)
    if _board_continues(quad, smooth, np.median(smooth[inside & region], axis=0)):
        return False
    # The writing inside must have the polarity of the board type (chalk brighter
    # than its board, marker darker): rejects floors, doors and windows.
    detail = (gray - filters.box_mean(gray, 3))[inside]
    dark_tail, bright_tail = np.percentile(detail, [0.5, 99.5])
    return bool(bright_tail > -dark_tail) == chalkboard


def detect_board(img: np.ndarray, chalkboard: bool | None = None) -> np.ndarray | None:
    """Corners (4, 2) of the board region in (x, y), or None if not found.

    None also when the board is cut by the image border, when it goes on past a side
    (multi-panel boards), or when no candidate is convincing: a wrong quad would warp
    the board, while None only means "use the photo as it is / ask the user".
    """
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    if chalkboard is None:
        chalkboard = enhance.is_chalkboard(color.rgb_to_gray(rgb))
    # The board is the largest structure of the photo: a 400-pixel copy is enough
    # and makes every step below cheap.
    factor = max(1, int(np.ceil(max(img.shape[:2]) / _DETECT_LONG_SIDE)))
    small = _downsample_color(rgb.astype(np.float32, copy=False), factor)
    smooth = _smooth(small)
    gray = color.rgb_to_gray(small)
    gradient = _color_gradient(smooth)

    best, best_area = None, 0.0
    for threshold in _FLAT_THRESHOLDS:
        for region in _candidate_regions(gradient < threshold, smooth):
            # Writing makes holes in the region and the outline is noisy: fill and
            # smooth it before fitting.
            region = morphology.opening(components.fill_holes(region), 3)
            quad = _fit_quad(region)
            if _is_board(quad, region, smooth, gray, chalkboard):
                area = abs(_signed_area(quad))
                if area > best_area:        # the largest valid quad wins
                    best, best_area = quad, area
    if best is None:
        return None
    # Pixel (i, j) of the reduced image is the mean of a factor x factor block whose
    # center is at (i + 0.5) * factor - 0.5 in the full image.
    return geometry.order_corners((best + 0.5) * factor - 0.5)


def find_corners(img: np.ndarray,
                 ask_user: Callable[[np.ndarray], np.ndarray | None] | None = None) -> np.ndarray | None:
    """Board corners: automatic detection first, then `ask_user(img)` if it fails.

    `ask_user` is how the caller gets corners from a person (e.g. io.select_points, a
    click window); it returns None when the person cancels. Whatever the reason the
    detection failed, the person decides. Without `ask_user`, a failure gives None.
    """
    corners = detect_board(img)
    if corners is None and ask_user is not None:
        corners = ask_user(img)
    return corners


def output_size(corners: np.ndarray) -> tuple[int, int]:
    """(width, height) of the rectified board: the longer of each pair of opposite edges."""
    tl, tr, br, bl = geometry.order_corners(corners)
    # Taking the longer edge keeps the resolution of the side nearest to the camera,
    # so strokes are not shrunk. The true aspect ratio of the board cannot be known
    # from 4 points alone (it needs the camera focal length); this is the usual
    # approximation and is close for moderate angles.
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(1, int(round(width))), max(1, int(round(height)))


def rectify(img: np.ndarray, corners: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Fronto-parallel view of the board. Default size (width, height) from corner distances."""
    # Corners may come from detect_board or be given by hand, in any order.
    corners = geometry.order_corners(corners)
    width, height = output_size(corners) if size is None else size
    # The 4 corners go to the 4 corners of the output rectangle (pixel centers).
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                      dtype=np.float64)
    H = geometry.find_homography(corners, target)
    return geometry.warp_perspective(img, H, (width, height))
