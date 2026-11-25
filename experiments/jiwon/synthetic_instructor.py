"""Synthetic instructor silhouette with an exact binary mask (NumPy only).

The figure is a set of parts (tapered capsules, ellipses, boxes) placed by a small
kinematic model: walking legs, arms solved with two-bone inverse kinematics, optional
chalk or eraser. Each part has a signed distance function; its coverage is
``clip(0.5 - sd / edge_width, 0, 1)`` (or a hard ``sd <= 0`` when ``edge_width == 0``).

Mask definition: a pixel is instructor if *any* part has non-zero coverage there, i.e.
``mask = alpha > 0``. With anti-aliased edges this includes the one-pixel blended border,
so every pixel outside the mask is untouched by the instructor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASE_PALETTE = {
    "skin": (0.85, 0.65, 0.52),
    "hair": (0.12, 0.09, 0.07),
    "shirt": (0.20, 0.35, 0.65),
    "pants": (0.15, 0.15, 0.18),
    "shoe": (0.05, 0.05, 0.05),
    "chalk": (0.97, 0.97, 0.94),
    "eraser": (0.45, 0.38, 0.30),
}

# Segment lengths are fractions of the figure height.
UPPER_ARM, FOREARM = 0.20, 0.18
SHOULDER_Y, HIP_Y = 0.80, 0.52


def make_palette(board_color, contrast: float | None) -> dict[str, np.ndarray]:
    """Instructor colours; ``contrast`` in [0, 1] blends them toward the board colour.

    ``contrast=None`` or 1 keeps the default clothing; 0 makes the instructor the exact
    board colour (the hardest case for any difference-based detector). The chalk and
    eraser keep their colours.
    """
    board = np.asarray(board_color, dtype=np.float64)
    palette = {}
    for name, rgb in BASE_PALETTE.items():
        c = np.asarray(rgb, dtype=np.float64)
        if contrast is not None and name not in ("chalk", "eraser"):
            c = board + contrast * (c - board)
        palette[name] = np.clip(c, 0.0, 1.0).astype(np.float32)
    return palette


@dataclass(frozen=True)
class Pose:
    """x is the body centre column, feet_y the floor row, height the figure height (pixels)."""

    x: float
    feet_y: float
    height: float
    walk_phase: float = 0.0
    walk_amount: float = 0.0  # 0 = standing, 1 = full stride
    lean: float = 0.0  # upper-body offset as a fraction of height
    left_hand: tuple[float, float] | None = None  # absolute target, None = idle swing
    right_hand: tuple[float, float] | None = None
    tool: str = "none"  # "none", "chalk" or "eraser" (held in the right hand)
    facing: int = 0  # walking direction for sprites (-1 left, +1 right, 0 unspecified); ignored by the figure
    sprite_pose: str = ""  # pose of a multi-pose sprite set ("standing", "pointing", ...); ignored by the figure


@dataclass(frozen=True)
class Part:
    kind: str  # "capsule", "ellipse" or "box"
    params: tuple
    color: str
    shade_radius: float


def _shoulder(pose: Pose, side: int) -> np.ndarray:
    return np.array([pose.x + pose.lean * pose.height + side * 0.105 * pose.height,
                     pose.feet_y - SHOULDER_Y * pose.height])


def _leg_offsets(pose: Pose) -> tuple[float, float, float, float]:
    """(left dx, right dx, left lift, right lift) of the feet in pixels."""
    amp = 0.10 * pose.height * pose.walk_amount
    lift = 0.04 * pose.height * pose.walk_amount
    s, c = np.sin(pose.walk_phase), np.cos(pose.walk_phase)
    return amp * s, -amp * s, lift * max(0.0, c), lift * max(0.0, -c)


def idle_hand(pose: Pose, side: int) -> np.ndarray:
    """Resting hand position for the arm on ``side`` (-1 left, +1 right)."""
    dx_left, dx_right, _, _ = _leg_offsets(pose)
    leg_dx = dx_left if side < 0 else dx_right
    return _shoulder(pose, side) + np.array([side * 0.03 * pose.height - 0.7 * leg_dx, 0.33 * pose.height])


def two_bone_ik(shoulder, target, l1, l2, side=1):
    """Return (elbow, hand, clamped). The reach is clamped; the elbow bends down and away
    from the body (``side`` is -1 for the left arm, +1 for the right arm)."""
    d = np.asarray(target, np.float64) - shoulder
    dist = float(np.hypot(*d))
    direction = d / dist if dist > 1e-9 else np.array([0.0, 1.0])
    reach = float(np.clip(dist, abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6))
    hand = shoulder + direction * reach
    a = (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach)
    hh = np.sqrt(max(l1 * l1 - a * a, 0.0))
    mid = shoulder + direction * a
    normal = np.array([-direction[1], direction[0]])
    candidates = (mid + normal * hh, mid - normal * hh)
    score = [c[1] + side * c[0] for c in candidates]
    elbow = candidates[0] if score[0] >= score[1] else candidates[1]
    return elbow, hand, bool(abs(reach - dist) > 1e-6)


def figure_parts(pose: Pose) -> tuple[list[Part], dict]:
    """Parts in painter order plus info (final hand positions, tool tip, clamp flags)."""
    h = pose.height

    def up(frac):
        return pose.feet_y - frac * h

    parts: list[Part] = []
    dxl, dxr, liftl, liftr = _leg_offsets(pose)
    for side, dx, lift in ((-1, dxl, liftl), (1, dxr, liftr)):
        hip = np.array([pose.x + side * 0.05 * h, up(HIP_Y)])
        foot = np.array([pose.x + side * 0.06 * h + dx, up(0.025) - lift])
        knee = (hip + foot) / 2 + np.array([0.3 * dx, 0.0])
        parts.append(Part("capsule", (*hip, *knee, 0.048 * h, 0.040 * h), "pants", 0.03 * h))
        parts.append(Part("capsule", (*knee, *foot, 0.040 * h, 0.032 * h), "pants", 0.025 * h))
        parts.append(Part("ellipse", (foot[0] + side * 0.012 * h, foot[1] + 0.012 * h, 0.065 * h, 0.028 * h),
                          "shoe", 0.02 * h))
    parts.append(Part("capsule", (pose.x - 0.05 * h, up(HIP_Y - 0.02), pose.x + 0.05 * h, up(HIP_Y - 0.02),
                                  0.075 * h, 0.075 * h), "pants", 0.05 * h))
    top = np.array([pose.x + pose.lean * h, up(SHOULDER_Y - 0.01)])
    parts.append(Part("capsule", (*top, pose.x, up(HIP_Y + 0.01), 0.115 * h, 0.09 * h), "shirt", 0.07 * h))

    info: dict = {"hands": {}, "clamped": {}, "tool_tip": None}
    forearm_dir = None
    targets = {-1: pose.left_hand, 1: pose.right_hand}
    for side in (-1, 1):
        shoulder = _shoulder(pose, side)
        target = idle_hand(pose, side) if targets[side] is None else np.asarray(targets[side], np.float64)
        elbow, hand, clamped = two_bone_ik(shoulder, target, UPPER_ARM * h, FOREARM * h, side)
        forearm = hand - elbow
        direction = forearm / (np.hypot(*forearm) + 1e-12)
        parts.append(Part("capsule", (*shoulder, *elbow, 0.034 * h, 0.030 * h), "shirt", 0.02 * h))
        parts.append(Part("capsule", (*elbow, *hand, 0.030 * h, 0.026 * h), "skin", 0.02 * h))
        parts.append(Part("ellipse", (*hand, 0.03 * h, 0.03 * h), "skin", 0.02 * h))
        key = "left" if side < 0 else "right"
        info["hands"][key] = (float(hand[0]), float(hand[1]))
        info["clamped"][key] = clamped
        if side > 0:
            forearm_dir = direction

    right = np.asarray(info["hands"]["right"])
    if pose.tool == "chalk":
        tip = right + forearm_dir * 0.035 * h
        parts.append(Part("capsule", (*right, *tip, 0.010 * h, 0.010 * h), "chalk", 0.008 * h))
        info["tool_tip"] = (float(tip[0]), float(tip[1]))
    elif pose.tool == "eraser":
        parts.append(Part("box", (*right, 0.06 * h, 0.04 * h), "eraser", 0.03 * h))
        info["tool_tip"] = (float(right[0]), float(right[1]))
    elif pose.tool != "none":
        raise ValueError("tool must be 'none', 'chalk' or 'eraser'")

    head_c = np.array([pose.x + 1.2 * pose.lean * h, up(0.925)])
    parts.append(Part("capsule", (pose.x + pose.lean * h, up(0.83), *head_c, 0.035 * h, 0.035 * h), "skin", 0.03 * h))
    parts.append(Part("ellipse", (*head_c, 0.05 * h, 0.066 * h), "skin", 0.04 * h))
    parts.append(Part("ellipse", (head_c[0], head_c[1] - 0.018 * h, 0.053 * h, 0.048 * h), "hair", 0.04 * h))
    return parts, info


def _bounds(part: Part) -> tuple[float, float, float, float]:
    p = part.params
    if part.kind == "capsule":
        r = max(p[4], p[5])
        return min(p[0], p[2]) - r, min(p[1], p[3]) - r, max(p[0], p[2]) + r, max(p[1], p[3]) + r
    return p[0] - p[2], p[1] - p[3], p[0] + p[2], p[1] + p[3]  # ellipse and box


def _sdf(part: Part, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    p = part.params
    if part.kind == "capsule":
        ax, ay, bx, by, ra, rb = p
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        t = np.clip(((X - ax) * abx + (Y - ay) * aby) / l2, 0.0, 1.0) if l2 > 1e-12 else 0.0
        dist = np.hypot(X - (ax + t * abx), Y - (ay + t * aby))
        return dist - (ra + (rb - ra) * t)
    if part.kind == "ellipse":
        cx, cy, rx, ry = p
        k = np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2)
        return (k - 1.0) * min(rx, ry)
    cx, cy, hw, hh = p
    qx, qy = np.abs(X - cx) - hw, np.abs(Y - cy) - hh
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)


def _coverage(sd: np.ndarray, edge_width: float) -> np.ndarray:
    if edge_width > 0:
        return np.clip(0.5 - sd / edge_width, 0.0, 1.0).astype(np.float32)
    return (sd <= 0).astype(np.float32)


def render_instructor(pose: Pose, shape: tuple[int, int], palette: dict[str, np.ndarray], edge_width: float = 1.0):
    """Return (alpha float32 (H, W), premultiplied RGB float32 (H, W, 3), info dict).

    Composite with ``frame = board * (1 - alpha[..., None]) + premultiplied``.
    """
    h, w = shape
    alpha = np.zeros(shape, np.float32)
    premultiplied = np.zeros((h, w, 3), np.float32)
    parts, info = figure_parts(pose)
    margin = edge_width + 1.0
    for part in parts:
        bx0, by0, bx1, by1 = _bounds(part)
        x0, x1 = max(int(np.floor(bx0 - margin)), 0), min(int(np.ceil(bx1 + margin)), w)
        y0, y1 = max(int(np.floor(by0 - margin)), 0), min(int(np.ceil(by1 + margin)), h)
        if x0 >= x1 or y0 >= y1:
            continue
        X = (np.arange(x0, x1) + 0.5)[None, :]
        Y = (np.arange(y0, y1) + 0.5)[:, None]
        sd = _sdf(part, X, Y)
        a = _coverage(sd, edge_width)
        inner = np.clip(-sd / part.shade_radius, 0.0, 1.0)
        color = palette[part.color][None, None, :] * (0.8 + 0.2 * inner)[..., None]
        a3 = a[..., None]
        win = (slice(y0, y1), slice(x0, x1))
        premultiplied[win] = premultiplied[win] * (1.0 - a3) + color * a3
        alpha[win] = alpha[win] * (1.0 - a) + a
    return alpha, premultiplied, info
