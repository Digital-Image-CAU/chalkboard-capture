"""Synthetic board: handwritten-style equations and diagrams (NumPy only).

Everything is deterministic given the ``numpy.random.Generator`` that is passed in.
Strokes are polylines in pixel coordinates (pixel (row i, col j) has its centre at
(j + 0.5, i + 0.5)). A board *state* is a set of visible stroke ids, so writing and
erasing are expressed by changing that set; the rendered state image is the exact
ground-truth board for every frame that uses the state.

Conventions follow the project: float32 RGB images in [0, 1].
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

STYLES = {
    "chalkboard": dict(
        base=(0.13, 0.27, 0.22),
        text=(0.95, 0.95, 0.92),
        accents=((0.95, 0.85, 0.45), (0.60, 0.80, 0.95)),
        variation=0.05,
    ),
    "whiteboard": dict(
        base=(0.90, 0.90, 0.88),
        text=(0.10, 0.10, 0.12),
        accents=((0.10, 0.20, 0.70), (0.75, 0.12, 0.12)),
        variation=0.02,
    ),
}


def quantize(img: np.ndarray) -> np.ndarray:
    """Round to the 8-bit grid and return float32, exactly like a PNG round trip."""
    q = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    return q.astype(np.float32) / np.float32(255.0)


def smooth_noise(shape: tuple[int, int], rng: np.random.Generator, cells: tuple[int, int] = (5, 7)) -> np.ndarray:
    """Low-frequency standard-normal field, bilinearly upsampled from a coarse grid."""
    h, w = shape
    cy, cx = cells
    coarse = rng.standard_normal((cy + 1, cx + 1))
    ys, xs = np.linspace(0, cy, h), np.linspace(0, cx, w)
    y0, x0 = np.minimum(ys.astype(int), cy - 1), np.minimum(xs.astype(int), cx - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = coarse[y0][:, x0] * (1 - fx) + coarse[y0][:, x0 + 1] * fx
    bottom = coarse[y0 + 1][:, x0] * (1 - fx) + coarse[y0 + 1][:, x0 + 1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


# --- Stroke font -----------------------------------------------------------------------
# Glyphs live in a unit box, x to the right and y downwards. Lowercase letters occupy
# y in [0.35, 1]; digits occupy the full height. Angles of _arc are in units of pi.

def _arc(cx, cy, rx, ry, t0, t1, n=14):
    theta = np.linspace(t0 * np.pi, t1 * np.pi, n)
    return np.stack([cx + rx * np.cos(theta), cy + ry * np.sin(theta)], axis=1)


def _line(*points):
    return np.array(points, dtype=np.float64)


def _join(*parts):
    return np.vstack([np.asarray(p, dtype=np.float64) for p in parts])


GLYPHS: dict[str, list[np.ndarray]] = {
    "0": [_arc(.5, .5, .38, .5, 0, 2, 20)],
    "1": [_line((.3, .25), (.55, 0), (.55, 1))],
    "2": [_join(_arc(.5, .28, .4, .28, 1, 2.35), _line((.1, 1), (.95, 1)))],
    "3": [_join(_arc(.45, .26, .38, .26, 1.1, 2.5), _arc(.45, .74, .45, .26, 1.5, 2.9))],
    "4": [_line((.7, 1), (.7, 0), (.05, .65), (.95, .65))],
    "5": [_join(_line((.85, 0), (.2, 0), (.15, .45)), _arc(.47, .68, .42, .32, 1.3, 2.8))],
    "6": [_join(_line((.8, .05), (.4, .2), (.17, .55)), _arc(.48, .7, .36, .3, 1, 3, 20))],
    "7": [_line((.1, 0), (.9, 0), (.4, 1))],
    "8": [_arc(.5, .26, .32, .26, 0, 2, 16), _arc(.5, .74, .4, .26, 0, 2, 16)],
    "9": [_arc(.5, .3, .36, .3, 0, 2, 16), _line((.86, .3), (.8, .7), (.4, 1))],
    "x": [_line((.1, .35), (.9, 1)), _line((.9, .35), (.1, 1))],
    "y": [_line((.1, .35), (.5, .85)), _line((.9, .35), (.3, 1.3))],
    "a": [_arc(.45, .68, .33, .32, 0, 2, 16), _line((.78, .36), (.78, 1))],
    "b": [_line((.15, 0), (.15, 1)), _arc(.5, .68, .35, .32, 0, 2, 16)],
    "c": [_arc(.55, .68, .38, .32, 1.75, .25)],
    "d": [_arc(.42, .68, .33, .32, 0, 2, 16), _line((.8, 0), (.8, 1))],
    "n": [_line((.15, .35), (.15, 1)), _line((.15, .55), (.3, .4), (.6, .36), (.8, .5), (.8, 1))],
    "I": [_line((.75, .1), (.65, 0), (.52, .12), (.47, .5), (.42, .88), (.3, 1), (.2, .92))],
    "R": [_line((0, .55), (.15, .5), (.38, 1), (.75, 0), (1.4, 0))],
    "+": [_line((.1, .5), (.9, .5)), _line((.5, .1), (.5, .9))],
    "-": [_line((.1, .5), (.9, .5))],
    "=": [_line((.1, .35), (.9, .35)), _line((.1, .65), (.9, .65))],
    "(": [_arc(1.0, .5, .75, .55, .7, 1.3, 10)],
    ")": [_arc(0.0, .5, .75, .55, -.3, .3, 10)],
    "/": [_line((.8, 0), (.2, 1))],
    ".": [_line((.5, .93), (.5, .97))],
    " ": [],
}
GLYPH_ADVANCE = {"1": .8, "I": .8, "R": 1.4, "(": .5, ")": .5, ".": .4, " ": .6}
GLYPH_WIDTH = 0.6  # glyph box width / height

# Every character is covered by GLYPHS ("^" marks the next character as a superscript).
EQUATION_POOL = (
    "x^2+3x-4=0", "(x+1)(x-4)=0", "y=ax+b", "a^2+b^2=c^2", "y=ax^2+bx+c",
    "x=a/b+c/d", "y=Rx+1", "I x^n dx", "(a+b)^2=a^2+2ab+b^2", "x^2-5x+6=0",
)


def layout_text(text, rng, *, origin, height, max_width=None) -> list[np.ndarray]:
    """Handwritten-style polylines (pixels) for one line of text, in writing order.

    ``origin`` is the top-left corner of the line box and ``height`` the glyph height.
    Each glyph gets a small random rotation, scale, baseline shift and spacing. The line
    is scaled down uniformly if it would be wider than ``max_width``.
    """
    cursor, strokes, superscript = 0.0, [], False
    rotation_center = np.array([0.5, 0.5])
    for ch in text:
        if ch == "^":
            superscript = True
            continue
        if ch not in GLYPHS:
            raise KeyError(f"no glyph for {ch!r}")
        scale = 0.55 if superscript else 1.0
        raise_by = -0.45 if superscript else 0.0
        superscript = False
        angle = np.deg2rad(rng.normal(0.0, 3.0))
        s = scale * rng.normal(1.0, 0.05)
        shift_y = rng.normal(0.0, 0.02)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        for stroke in GLYPHS[ch]:
            q = (stroke - rotation_center) @ rot.T * s + rotation_center
            strokes.append(np.stack([cursor + q[:, 0] * GLYPH_WIDTH, q[:, 1] + raise_by + shift_y], axis=1))
        cursor += (GLYPH_ADVANCE.get(ch, 1.0) * scale + rng.uniform(0.10, 0.22)) * GLYPH_WIDTH
    px = float(height)
    if max_width is not None and cursor * px > max_width:
        px = max_width / cursor
    origin = np.asarray(origin, dtype=np.float64)
    return [origin + s * px for s in strokes]


# --- Diagrams --------------------------------------------------------------------------

def _arrow_head(tip, direction, size):
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, dtype=np.float64)
    return _join([tip - d * size * 1.6 + n * size], [tip], [tip - d * size * 1.6 - n * size])


def axes_plot(box, rng) -> list[np.ndarray]:
    """Two arrowed axes, a curve (parabola or sine) and three ticks."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ox, oy = x0 + 0.12 * w, y1 - 0.12 * h
    head = 0.04 * min(w, h)
    strokes = [
        _line((ox, oy + 0.06 * h), (ox, y0)), _arrow_head((ox, y0), (0, -1), head),
        _line((x0, oy), (x1, oy)), _arrow_head((x1, oy), (1, 0), head),
    ]
    u = np.linspace(0.0, 1.0, 40)
    xs = ox + 0.06 * w + u * (x1 - ox - 0.1 * w)
    if rng.integers(2):
        sign = 1.0 if rng.integers(2) else -1.0
        ys = (oy - 0.45 * h) - sign * 0.3 * h * (1 - (2 * u - 1) ** 2)
    else:
        ys = (oy - 0.45 * h) - 0.3 * h * np.sin(2 * np.pi * 1.2 * u)
    strokes.append(np.stack([xs, np.clip(ys, y0 + 0.08 * h, oy - 0.04 * h)], axis=1))
    for k in (8, 20, 32):
        strokes.append(_line((xs[k], oy - 0.025 * h), (xs[k], oy + 0.025 * h)))
    return strokes


def circle_diagram(box, rng) -> list[np.ndarray]:
    x0, y0, x1, y1 = box
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    r = 0.42 * min(x1 - x0, y1 - y0)
    angle = rng.uniform(-0.8, 0.8)
    rim = c + r * np.array([np.cos(angle), np.sin(angle)])
    return [_arc(c[0], c[1], r, r, 1.5, 3.5, 40), _line(c, rim), _line(c - (2.0, 0), c + (2.0, 0))]


def triangle_diagram(box, rng) -> list[np.ndarray]:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    a = np.array([x0 + 0.08 * w, y1 - 0.08 * h]) + rng.normal(0, 0.01 * w, 2)
    b = np.array([x1 - 0.08 * w, y1 - 0.08 * h]) + rng.normal(0, 0.01 * w, 2)
    c = np.array([x0 + rng.uniform(0.3, 0.7) * w, y0 + 0.08 * h])
    right_angle = 0.07 * min(w, h)
    return [_join([a], [b], [c], [a]), _line((a[0] + right_angle, a[1]), (a[0] + right_angle, a[1] - right_angle),
                                              (a[0], a[1] - right_angle))]


# --- Rasterisation ---------------------------------------------------------------------

def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    seg = np.hypot(*np.diff(points, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-9:
        return np.vstack([points[:1], points[:1]])
    t = np.linspace(0.0, total, max(2, int(np.ceil(total / spacing)) + 1))
    return np.stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])], axis=1)


def wobble(points: np.ndarray, rng: np.random.Generator, amplitude: float, length: float) -> np.ndarray:
    """Smooth lateral hand tremor: random offsets at anchors every ``length`` pixels."""
    seg = np.hypot(*np.diff(points, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    anchors = np.arange(0.0, s[-1] + length, length)
    offsets = rng.normal(0.0, amplitude, (len(anchors), 2))
    return points + np.stack([np.interp(s, anchors, offsets[:, 0]), np.interp(s, anchors, offsets[:, 1])], axis=1)


def rasterize_polyline(points: np.ndarray, width: float, shape: tuple[int, int]):
    """Anti-aliased coverage of a thick polyline: (y0, x0, alpha float32) or None if outside."""
    h, w = shape
    r = width / 2.0
    x0 = max(int(np.floor(points[:, 0].min() - r - 1)), 0)
    x1 = min(int(np.ceil(points[:, 0].max() + r + 1)), w)
    y0 = max(int(np.floor(points[:, 1].min() - r - 1)), 0)
    y1 = min(int(np.ceil(points[:, 1].max() + r + 1)), h)
    if x0 >= x1 or y0 >= y1:
        return None
    ys = (np.arange(y0, y1) + 0.5)[:, None]
    xs = (np.arange(x0, x1) + 0.5)[None, :]
    d2 = np.full((y1 - y0, x1 - x0), np.inf)
    reach = r + 1.0
    for a, b in zip(points[:-1], points[1:]):
        sx0, sx1 = max(int(np.floor(min(a[0], b[0]) - reach)), x0), min(int(np.ceil(max(a[0], b[0]) + reach)), x1)
        sy0, sy1 = max(int(np.floor(min(a[1], b[1]) - reach)), y0), min(int(np.ceil(max(a[1], b[1]) + reach)), y1)
        if sx0 >= sx1 or sy0 >= sy1:
            continue
        X, Y = xs[:, sx0 - x0:sx1 - x0], ys[sy0 - y0:sy1 - y0]
        abx, aby = b[0] - a[0], b[1] - a[1]
        l2 = abx * abx + aby * aby
        t = np.clip(((X - a[0]) * abx + (Y - a[1]) * aby) / l2, 0.0, 1.0) if l2 > 1e-12 else 0.0
        dx, dy = X - (a[0] + t * abx), Y - (a[1] + t * aby)
        view = d2[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        np.minimum(view, dx * dx + dy * dy, out=view)
    return y0, x0, np.clip(r + 0.5 - np.sqrt(d2), 0.0, 1.0).astype(np.float32)


# --- Board model -----------------------------------------------------------------------

@dataclass(eq=False)
class Stroke:
    id: int
    group: int
    points: np.ndarray  # (N, 2) pixels, in writing order
    width: float
    color: tuple[float, float, float]


@dataclass(frozen=True)
class Group:
    name: str
    kind: str  # "equation" (erasable text), "diagram", or "static" (never edited)
    stroke_ids: tuple[int, ...]
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


class BoardModel:
    """Strokes, their coverage patches, and a renderer for any set of visible strokes."""

    def __init__(self, shape, style, base, strokes, groups, patches):
        self.shape = shape
        self.style = style
        self.base = base
        self.strokes = strokes
        self.groups = groups
        self._patches = patches
        self.stroke_starts = np.array([s.points[0] for s in strokes])
        self.stroke_ends = np.array([s.points[-1] for s in strokes])
        self.stroke_centers = np.array([(s.points.min(axis=0) + s.points.max(axis=0)) / 2 for s in strokes])

    def group_ids(self, *, kind: str | None = None, names: Iterable[str] | None = None) -> list[int]:
        wanted = None if names is None else set(names)
        return [i for i, g in enumerate(self.groups)
                if (kind is None or g.kind == kind) and (wanted is None or g.name in wanted)]

    def render(self, visible: Iterable[int]) -> np.ndarray:
        """Ground-truth board image (float32 RGB, 8-bit grid) with the given strokes drawn."""
        out = self.base.copy()
        for sid in sorted(set(visible)):
            patch = self._patches[sid]
            if patch is None:
                continue
            y0, x0, alpha = patch
            a = alpha[..., None]
            win = out[y0:y0 + alpha.shape[0], x0:x0 + alpha.shape[1]]
            win[...] = win * (1.0 - a) + np.asarray(self.strokes[sid].color, np.float32) * a
        return quantize(out)


def build_board(width: int, height: int, style: str, rng: np.random.Generator) -> BoardModel:
    """Left column: three equation lines; right: a plot (erasable); bottom: static content."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}")
    spec = STYLES[style]
    shape = (height, width)
    stroke_width = max(1.5, 0.011 * height)
    char_h = 0.09 * height
    left, max_w = 0.05 * width, 0.45 * width

    base_color = np.asarray(spec["base"], np.float32)
    field = smooth_noise(shape, rng)
    grain = rng.standard_normal(shape).astype(np.float32)
    base = quantize(base_color * (1 + spec["variation"] * field[..., None]) + 0.006 * grain[..., None])
    chalk_grain = rng.random(shape).astype(np.float32)

    picks = [EQUATION_POOL[i] for i in rng.permutation(len(EQUATION_POOL))[:4]]
    accents = list(spec["accents"])
    plan: list[tuple[str, str, list[np.ndarray], tuple[float, float, float]]] = []
    for k, top in enumerate((0.08, 0.25, 0.42)):
        plan.append((f"equation_{k}", "equation",
                     layout_text(picks[k], rng, origin=(left, top * height), height=char_h, max_width=max_w),
                     spec["text"]))
    plot_box = (0.55 * width, 0.08 * height, 0.95 * width, 0.50 * height)
    plan.append(("plot", "diagram", axes_plot(plot_box, rng), accents[int(rng.integers(len(accents)))]))
    plan.append(("footer", "static",
                 layout_text(picks[3], rng, origin=(left, 0.74 * height), height=char_h, max_width=max_w),
                 spec["text"]))
    lower_box = (0.58 * width, 0.62 * height, 0.95 * width, 0.93 * height)
    shape_fn = triangle_diagram if rng.integers(2) else circle_diagram
    plan.append(("figure", "static", shape_fn(lower_box, rng), accents[int(rng.integers(len(accents)))]))

    strokes, groups, patches = [], [], []
    spacing = max(1.5, 0.8 * stroke_width)
    for gi, (name, kind, polylines, color) in enumerate(plan):
        ids = []
        for poly in polylines:
            pts = resample_polyline(poly, spacing)
            pts = wobble(pts, rng, 0.35 * stroke_width, 8.0 * stroke_width)
            tint = np.clip(np.asarray(color) + rng.normal(0, 0.02, 3), 0, 1)
            stroke = Stroke(len(strokes), gi, pts, stroke_width, tuple(float(c) for c in tint))
            patch = rasterize_polyline(pts, stroke_width, shape)
            if patch is not None:
                y0, x0, alpha = patch
                alpha *= 0.8 + 0.2 * chalk_grain[y0:y0 + alpha.shape[0], x0:x0 + alpha.shape[1]]
            strokes.append(stroke)
            patches.append(patch)
            ids.append(stroke.id)
        pts_all = np.vstack([strokes[i].points for i in ids])
        lo, hi = pts_all.min(axis=0), pts_all.max(axis=0)
        groups.append(Group(name, kind, tuple(ids), (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))))
    return BoardModel(shape, style, base, strokes, groups, patches)
