"""Synthetic lecture V2 (P0): real board photographs and long, natural instructor timelines.

V2 reuses the V1 machinery unchanged: the procedural instructor (``synthetic_instructor``), the
frame compositor (``synthetic_lecture.iter_synthetic_frames``), the writer (``save_plan``) and the
reader (``SyntheticSequence``). Only the board and the scenario timelines are new.

Ground truth stays exact for the same reason as in V1: each frame is composited from one alpha
map, and the mask is ``alpha > 0`` of that same array (see ``iter_synthetic_frames``). The board
photo is the clean-board ground truth for every frame (one board state; P0 has no writing).

Seeds: the timeline uses ``default_rng([seed, 1, 100 + scenario_index])`` (disjoint from V1),
and sensor noise of frame ``i`` uses ``[seed, 2, i]`` like V1.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

import synthetic_lecture as sl
from synthetic_assets import ASSETS, DEFAULT_ASSET, load_board
from synthetic_board import quantize
from synthetic_instructor import Pose, idle_hand, render_instructor
from synthetic_sprites import (DEFAULT_POSE, MultiPoseRenderer, SpriteRenderer, check_quality, is_sprite_set,
                               load_sprite, load_sprite_set, sprite_quality)

SCHEMA_VERSION = 2
SCENARIOS = ("moving_long", "stationary_long")
DESCRIPTIONS = {
    "moving_long": "The instructor walks between random positions along the board with short pauses and pointing.",
    "stationary_long": "The instructor walks in, stands completely still pointing at the board for half of the clip, "
                       "moves, and leaves.",
}
# stationary_long phases as fractions of the clip (0.5 of 30 s = 15 s of stillness).
STATIONARY_PHASES = (("enter", 0.13), ("raise_hand", 0.03), ("stationary", 0.50), ("lower_hand", 0.03),
                     ("moving", 0.10), ("standing", 0.05), ("leaving", 0.10), ("absent", 0.06))
MOVING_PAUSE_SECONDS = (0.4, 1.5)
MOVING_SPEED = (0.07, 0.14)  # mean speed in frame widths per second; min-jerk peaks are 1.875x (about 1 m/s)

# Physical scale of each board view, used to size photographic sprites: (metres spanned by the frame
# height, height of the frame's bottom edge above the floor in metres). These are ESTIMATES from the
# writing size and typical board/tray heights, not measurements; tune with ``sprite_scale``.
BOARD_SCALE = {
    "chalk_black_sparse": (1.4, 1.0),
    "chalk_gray_dense": (1.2, 0.9),
    "chalk_green_wide": (2.6, 0.75),
    "chalk_brown_cc0": (1.0, 1.25),
    "whiteboard_accessmath": (1.6, 0.7),
}
SPRITE_FLIPS = ("auto", "none", "always")
SPRITE_FIELDS = ("sprite", "sprite_flip", "sprite_scale")
# Sprite sets: timeline phase -> pose sub-directory. Every other phase (walking, standing, pauses,
# entering, leaving, stillness) uses the reference pose "standing". No V2 scenario has a "writing"
# phase yet, because photo boards have no writing events; the mapping is ready for one.
PHASE_POSES = {"pointing": "pointing", "writing": "writing"}


@dataclass(frozen=True)
class SyntheticConfigV2:
    width: int = 640
    height: int = 360
    frame_count: int = 900
    fps: float = 30.0
    seed: int = 0
    background: str = DEFAULT_ASSET
    noise_sigma: float = 0.003
    edge_width: float = 1.0
    instructor_height: float = 0.9
    sprite: str = ""  # sprite directory; empty = procedural figure (P0 behaviour)
    sprite_flip: str = "auto"  # "auto": face the walking direction, "none", "always"
    sprite_scale: float = 1.0  # multiplier on the board-calibrated person height

    def __post_init__(self) -> None:
        if self.background not in ASSETS:
            raise ValueError(f"background must be one of {sorted(ASSETS)}")
        for name in ("fps", "noise_sigma", "edge_width", "instructor_height", "sprite_scale"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be a real number")
            object.__setattr__(self, name, float(value))  # identical metadata for 30 and 30.0
        if not isinstance(self.sprite, str):
            raise ValueError("sprite must be a directory path string")
        if self.sprite_flip not in SPRITE_FLIPS:
            raise ValueError(f"sprite_flip must be one of {SPRITE_FLIPS}")
        if not 0.5 <= self.sprite_scale <= 2.0:
            raise ValueError("sprite_scale must be in [0.5, 2]")
        self.render_config()  # validates the shared fields with the V1 rules

    def metadata_dict(self) -> dict:
        """Config for metadata.json; sprite fields are omitted for the procedural figure (P0 files unchanged)."""
        data = asdict(self)
        if not self.sprite:
            for name in SPRITE_FIELDS:
                data.pop(name)
        return data

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps

    def render_config(self) -> sl.SyntheticConfig:
        """The V1 config used by the shared compositor."""
        return sl.SyntheticConfig(
            width=self.width, height=self.height, frame_count=self.frame_count, fps=self.fps, seed=self.seed,
            board_style=ASSETS[self.background].kind, noise_sigma=self.noise_sigma, edge_width=self.edge_width,
            instructor_height=self.instructor_height)


class PhotoBoard:
    """Board model with a single fixed state: the board photograph (writing included)."""

    def __init__(self, image: np.ndarray, provenance: dict):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.float32:
            raise ValueError("board image must be float32 (H, W, 3)")
        if not np.array_equal(image, quantize(image)):
            raise ValueError("board image must lie on the 8-bit grid")
        self.base = image
        self.provenance = provenance
        self.strokes: list = []
        self.groups: list = []

    @property
    def shape(self) -> tuple[int, int]:
        return self.base.shape[:2]

    def render(self, visible) -> np.ndarray:
        if visible:
            raise ValueError("a photo board has no removable strokes in P0")
        return self.base.copy()


def _min_jerk(n: int) -> np.ndarray:
    """Normalised minimum-jerk positions for steps 1..n (ends at 1, zero end velocities)."""
    t = np.arange(1, n + 1) / n
    return 10 * t**3 - 15 * t**4 + 6 * t**5


class _Motion:
    """Builds V1 FrameSpecs from walks, holds and arm gestures, tracking position and gait phase.

    With ``sprite_geometry = (height_px, feet_y)`` the poses describe a rigid photographic sprite:
    no gait or arm parameters, and ``facing`` follows the walking direction. Gestures then become
    holds, so "raise_hand"/"pointing" frames show the same still sprite.
    """

    def __init__(self, config: SyntheticConfigV2, sprite_geometry: tuple[int, float] | None = None,
                 phase_poses: dict[str, str] | None = None):
        self.config = config
        self.sprite = sprite_geometry is not None
        self.phase_poses = phase_poses  # sprite sets: phase -> pose name (others use DEFAULT_POSE)
        if self.sprite:
            self.h, self.feet_y = float(sprite_geometry[0]), float(sprite_geometry[1])
        else:
            self.h = config.instructor_height * config.height
            self.feet_y = 0.99 * config.height
        self.x = 0.0
        self.walk_phase = 0.0
        self.facing = 1
        self.specs: list[sl.FrameSpec] = []

    def _pose(self, **kw) -> Pose:
        if self.sprite:
            return Pose(x=float(self.x), feet_y=self.feet_y, height=self.h, facing=self.facing)
        return Pose(x=float(self.x), feet_y=self.feet_y, height=self.h, **kw)

    def _emit(self, phase: str, pose: Pose | None) -> None:
        if pose is not None and self.phase_poses is not None:
            pose = replace(pose, sprite_pose=self.phase_poses.get(phase, DEFAULT_POSE))
        self.specs.append(sl.FrameSpec(len(self.specs), phase, pose, frozenset(), sl.Illumination()))

    def pointing_target(self) -> tuple[float, float]:
        return float(self.x + 0.26 * self.h), float(self.feet_y - 0.92 * self.h)

    def walk(self, n: int, x_to: float, phase: str) -> None:
        """Minimum-jerk walk; the stride fades in and out with the speed."""
        if n <= 0:
            self.x = float(x_to)
            return
        x_from = self.x
        if x_to != x_from:
            self.facing = 1 if x_to > x_from else -1
        xs = x_from + (x_to - x_from) * _min_jerk(n)
        peak = max(1.875 * abs(x_to - x_from) / n, 1e-9)  # peak min-jerk speed in pixels per frame
        for x in xs:
            step = abs(x - self.x)
            self.walk_phase += step * 2 * np.pi / (0.9 * self.h)
            self.x = float(x)
            amount = float(min(1.0, step / peak))
            self._emit(phase, self._pose(walk_phase=self.walk_phase, walk_amount=amount,
                                         lean=0.012 * amount * np.sin(self.walk_phase)))

    def gesture(self, n: int, phase: str, *, start: float, end: float) -> None:
        """Move the right hand between rest (0) and pointing (1) with a smoothstep profile."""
        for k in range(1, n + 1):
            w = start + (end - start) * sl._smoothstep(k / n)
            self._emit(phase, self._hand_pose(w))

    def hold(self, n: int, phase: str, *, pointing: float) -> None:
        """Identical pose for n frames (the instructor is perfectly still)."""
        pose = self._hand_pose(pointing)
        for _ in range(max(n, 0)):
            self._emit(phase, pose)

    def _hand_pose(self, w: float) -> Pose:
        base = self._pose()
        if w <= 0 or self.sprite:
            return base
        rest = idle_hand(base, +1)
        hand = rest + w * (np.asarray(self.pointing_target()) - rest)
        return self._pose(right_hand=(float(hand[0]), float(hand[1])))

    def absent(self, n: int) -> None:
        for _ in range(max(n, 0)):
            self._emit("absent", None)


def _clip_x(config: SyntheticConfigV2, x: float) -> float:
    return float(np.clip(x, 0.1 * config.width, 0.9 * config.width))


def _moving_long(config: SyntheticConfigV2, rng: np.random.Generator, sprite_geometry=None,
                 phase_poses=None) -> list[sl.FrameSpec]:
    """Walk between random waypoints with short pauses (some with pointing) until the clip ends."""
    motion = _Motion(config, sprite_geometry, phase_poses)
    w, n, fps = config.width, config.frame_count, config.fps
    motion.x = float(rng.uniform(0.15, 0.85) * w)
    while len(motion.specs) < n:
        target = motion.x
        while abs(target - motion.x) < 0.15 * w:
            target = float(rng.uniform(0.1, 0.9) * w)
        speed = rng.uniform(*MOVING_SPEED) * w
        motion.walk(max(1, int(round(abs(target - motion.x) / speed * fps))), target, "moving")
        pause = max(1, int(round(rng.uniform(*MOVING_PAUSE_SECONDS) * fps)))
        if rng.random() < 0.5:
            ramp = max(1, pause // 3)
            motion.gesture(ramp, "pointing", start=0.0, end=1.0)
            motion.hold(max(pause - 2 * ramp, 0), "pointing", pointing=1.0)
            motion.gesture(ramp, "pointing", start=1.0, end=0.0)
        else:
            motion.hold(pause, "pause", pointing=0.0)
    return motion.specs[:n]


def _stationary_long(config: SyntheticConfigV2, rng: np.random.Generator, sprite_geometry=None,
                     phase_poses=None) -> list[sl.FrameSpec]:
    motion = _Motion(config, sprite_geometry, phase_poses)
    w = config.width
    counts = dict(zip((p for p, _ in STATIONARY_PHASES), sl._split(config.frame_count, [f for _, f in STATIONARY_PHASES])))
    stand = _clip_x(config, rng.uniform(0.3, 0.6) * w)
    second = _clip_x(config, stand + rng.choice([-1, 1]) * rng.uniform(0.2, 0.3) * w)
    motion.x = -0.3 * motion.h
    motion.walk(counts["enter"], stand, "enter")
    motion.gesture(counts["raise_hand"], "raise_hand", start=0.0, end=1.0)
    motion.hold(counts["stationary"], "stationary", pointing=1.0)
    motion.gesture(counts["lower_hand"], "lower_hand", start=1.0, end=0.0)
    motion.walk(counts["moving"], second, "moving")
    motion.hold(counts["standing"], "standing", pointing=0.0)
    motion.walk(counts["leaving"], w + 0.3 * motion.h + 0.05 * w, "leaving")
    motion.absent(counts["absent"])
    return motion.specs


BUILDERS = {"moving_long": _moving_long, "stationary_long": _stationary_long}


def sprite_geometry(config: SyntheticConfigV2, person_height_m: float) -> tuple[int, float]:
    """(sprite height in pixels, feet row) from the board's estimated physical scale."""
    frame_m, bottom_m = BOARD_SCALE[config.background]
    height_px = int(round(person_height_m / frame_m * config.height * config.sprite_scale))
    return height_px, config.height * (1.0 + bottom_m / frame_m)


def build_plan_v2(scenario: str, config: SyntheticConfigV2 | None = None, board: PhotoBoard | None = None) -> sl.Plan:
    """Per-frame plan; ``board`` may be injected (tests), otherwise the configured photo is loaded.

    With ``config.sprite`` the plan carries a ``SpriteRenderer`` (``plan.renderer``) and a description
    of the instructor (``plan.instructor``); otherwise the procedural figure is used as in P0.
    """
    config = config or SyntheticConfigV2()
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if board is None:
        board = PhotoBoard(*load_board(config.background, config.width, config.height))
    if board.shape != (config.height, config.width):
        raise ValueError(f"board shape {board.shape} does not match the config {(config.height, config.width)}")
    renderer, geometry, instructor, phase_poses = None, None, None, None
    if config.sprite:
        frame_m, bottom_m = BOARD_SCALE[config.background]
        scale_estimate = {"frame_height_m": frame_m, "frame_bottom_above_floor_m": bottom_m,
                          "sprite_scale": config.sprite_scale}
        if is_sprite_set(config.sprite):
            sprites = load_sprite_set(config.sprite)
            qualities = {}
            for name, sprite in sprites.items():
                qualities[name] = sprite_quality(sprite)
                check_quality(qualities[name])
            geometry = sprite_geometry(config, sprites[DEFAULT_POSE].source.person_height_m)
            renderer = MultiPoseRenderer(sprites, geometry[0], config.sprite_flip)
            phase_poses = {phase: pose for phase, pose in PHASE_POSES.items() if pose in sprites}
            instructor = {
                "type": "sprite_set", "directory": str(config.sprite), "reference_pose": DEFAULT_POSE,
                "phase_to_pose": phase_poses, "default_pose": DEFAULT_POSE,
                "poses": {name: {"directory": s.directory, "source": s.source.to_dict(), "sha256": s.sha256,
                                 "quality": qualities[name]} for name, s in sprites.items()},
                "height_px": geometry[0], "scale": renderer.scale, "feet_y": geometry[1], "flip": config.sprite_flip,
                "anchor": "alpha-weighted column of the lower body (rows 40-100% of each silhouette)",
                "board_scale_estimate": scale_estimate,
            }
        else:
            sprite = load_sprite(config.sprite)
            quality = sprite_quality(sprite)
            check_quality(quality)
            geometry = sprite_geometry(config, sprite.source.person_height_m)
            renderer = SpriteRenderer(sprite, geometry[0], config.sprite_flip)
            instructor = {
                "type": "sprite", "directory": sprite.directory, "source": sprite.source.to_dict(), "sha256": sprite.sha256,
                "quality": quality, "height_px": geometry[0], "feet_y": geometry[1], "flip": config.sprite_flip,
                "board_scale_estimate": scale_estimate,
            }
    rng = np.random.default_rng([config.seed, 1, 100 + SCENARIOS.index(scenario)])
    specs = BUILDERS[scenario](config, rng, geometry, phase_poses)
    if len(specs) != config.frame_count or [s.index for s in specs] != list(range(config.frame_count)):
        raise RuntimeError("timeline does not cover every frame exactly once")
    plan = sl.Plan(scenario, config.render_config(), board, specs, None, renderer)
    plan.instructor = instructor
    return plan


def instructor_alpha(plan: sl.Plan, pose: Pose | None) -> np.ndarray:
    """The alpha the compositor uses for one pose (independent re-render for verification)."""
    shape = plan.board.shape
    if pose is None:
        return np.zeros(shape, np.float32)
    if plan.renderer is not None:
        return plan.renderer(pose, shape)[0]
    palette = sl.make_palette(plan.board.base.mean(axis=(0, 1)), plan.contrast)
    return render_instructor(pose, shape, palette, plan.config.edge_width)[0]


def phase_table(specs: list[sl.FrameSpec], fps: float) -> list[dict]:
    """Contiguous phases with first/last frame and duration in seconds (and the sprite pose, if any)."""
    table = []
    for spec in specs:
        if table and table[-1]["phase"] == spec.phase:
            table[-1]["last_frame"] = spec.index
        else:
            table.append({"phase": spec.phase, "first_frame": spec.index, "last_frame": spec.index})
            if spec.pose is not None and spec.pose.sprite_pose:
                table[-1]["sprite_pose"] = spec.pose.sprite_pose
    for row in table:
        row["seconds"] = (row["last_frame"] - row["first_frame"] + 1) / fps
    return table


def longest_static_run(specs: list[sl.FrameSpec]) -> tuple[int, int]:
    """(first frame, length) of the longest run of identical, present instructor poses."""
    best, start = (0, 0), None
    for i, spec in enumerate(specs):
        if spec.pose is not None and i > 0 and spec.pose == specs[i - 1].pose:
            start = i - 1 if start is None else start
            if i - start + 1 > best[1]:
                best = (start, i - start + 1)
        else:
            start = None
    return best


def save_sequence_v2(scenario: str, config: SyntheticConfigV2, out_dir: str | Path, *, video: bool = False,
                     force: bool = False, board: PhotoBoard | None = None) -> dict:
    """Write a V2 scenario in the V1 layout (readable by ``SyntheticSequence``), schema_version 2."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} is not empty; choose another directory or pass force=True")
    plan = build_plan_v2(scenario, config, board)
    start, length = longest_static_run(plan.specs)
    extra = {
        "generator": "synthetic_lecture_v2 (P0)" if plan.instructor is None else "synthetic_lecture_v2 (P1 sprite)",
        "background": plan.board.provenance,
        "timeline": phase_table(plan.specs, config.fps),
        "longest_still_interval": {"first_frame": start, "frames": length, "seconds": length / config.fps},
    }
    if plan.instructor is not None:
        extra["instructor"] = plan.instructor
    return sl.save_plan(plan, out, description=DESCRIPTIONS[scenario], config_dict=config.metadata_dict(),
                        schema_version=SCHEMA_VERSION, extra=extra, video=video, force=True)


def verify_saved_sequence(directory: str | Path, board: PhotoBoard | None = None) -> dict:
    """Re-render a saved V2 scenario from its metadata and compare every stored file bit for bit.

    Checks: identical frames (determinism and exact storage); stored mask == alpha > 0 of the
    alpha used for compositing; frame pixels outside the mask == quantize(board + noise of that
    frame); board ground truth == the photo; dtype, shape and value range; still interval length.
    """
    seq = sl.load_sequence(directory)
    meta = seq.metadata
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("not a V2 sequence")
    config = SyntheticConfigV2(**meta["config"])
    plan = build_plan_v2(meta["scenario"], config, board)
    shape = (config.height, config.width)
    report = {"frames": 0, "frames_identical": 0, "masks_equal_alpha": 0, "outside_mask_exact": 0,
              "board_exact": 0, "dtype_shape_range_ok": 0, "max_abs_outside_residual": 0.0}
    board_image = plan.board.base
    for spec, item in zip(plan.specs, sl.iter_synthetic_frames(plan)):
        i = spec.index
        frame, mask, gt_board = seq.frame(i), seq.mask(i), seq.board(i)
        alpha = instructor_alpha(plan, spec.pose)
        expected_outside = board_image
        if config.noise_sigma > 0:
            noise = np.random.default_rng([config.seed, 2, i]).normal(0.0, config.noise_sigma, frame.shape)
            expected_outside = quantize(board_image + noise.astype(np.float32))
        outside = ~mask
        report["frames"] += 1
        report["frames_identical"] += bool(np.array_equal(frame, item.frame))
        report["masks_equal_alpha"] += bool(np.array_equal(mask, alpha > 0) and np.array_equal(mask, item.mask))
        report["outside_mask_exact"] += bool(np.array_equal(frame[outside], expected_outside[outside]))
        report["board_exact"] += bool(np.array_equal(gt_board, board_image))
        report["dtype_shape_range_ok"] += bool(
            frame.dtype == np.float32 and frame.shape == shape + (3,) and mask.dtype == np.bool_ and mask.shape == shape
            and float(frame.min()) >= 0.0 and float(frame.max()) <= 1.0)
        if outside.any():
            report["max_abs_outside_residual"] = max(report["max_abs_outside_residual"],
                                                     float(np.abs(frame[outside] - expected_outside[outside]).max()))
    report["all_passed"] = all(report[k] == report["frames"] for k in
                               ("frames_identical", "masks_equal_alpha", "outside_mask_exact", "board_exact",
                                "dtype_shape_range_ok"))
    report["longest_still_interval"] = meta["longest_still_interval"]
    masks_still = 0
    run = meta["longest_still_interval"]
    if run["frames"]:
        first = seq.mask(run["first_frame"])
        masks_still = sum(np.array_equal(first, seq.mask(i))
                          for i in range(run["first_frame"], run["first_frame"] + run["frames"]))
    report["still_interval_masks_identical"] = masks_still == run["frames"]
    report["all_passed"] = report["all_passed"] and report["still_interval_masks_identical"]
    (Path(directory) / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
