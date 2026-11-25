"""Reproducible synthetic lecture data with ground-truth instructor masks.

Pipeline: build a board (``synthetic_board``) -> build a per-frame plan for a scenario
(instructor pose, visible strokes, illumination) -> render frames with the silhouette
(``synthetic_instructor``) -> save frames, masks, boards and metadata.

Image conventions follow the project: float32 RGB in [0, 1], bool masks with True =
instructor. Frames are rounded to the 8-bit grid, so PNG files round-trip exactly.

Determinism: the board uses ``default_rng([seed, 0])`` (the same board for every
scenario with a given seed), the scenario timeline uses ``[seed, 1, scenario_index]``
and the sensor noise of frame ``i`` uses ``[seed, 2, i]`` (frames are independent).

Ground truth for a frame: ``board`` is the board at nominal illumination without the
instructor, and the frame equals ``quantize((board * (1 - alpha) + instructor) * L + noise)``
with ``L = illumination_field(...)``. Pixels outside the mask therefore equal
``quantize(board * L + noise)``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from synthetic_board import BoardModel, build_board, quantize
from synthetic_instructor import Pose, idle_hand, make_palette, render_instructor

SCENARIOS = ("moving", "stationary", "writing", "erasing", "leaving", "low_contrast", "illumination", "lecture")
DESCRIPTIONS = {
    "moving": "The instructor walks back and forth in front of a static, fully written board.",
    "stationary": "The instructor walks in, then stands perfectly still pointing at the board.",
    "writing": "The instructor writes new equations and a plot; the board content grows.",
    "erasing": "The instructor sweeps an eraser over the equations; the board content shrinks.",
    "leaving": "The instructor stands, walks out of the frame, and the clean board stays visible.",
    "low_contrast": "Walking instructor whose clothes are nearly the board colour.",
    "illumination": "Walking instructor under a drifting gain, a rotating gradient and an abrupt exposure step.",
    "lecture": "Enter, write, point, erase, stand, leave, absent: all phases in one clip.",
}
LOW_CONTRAST = 0.12
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SyntheticConfig:
    width: int = 640
    height: int = 360
    frame_count: int = 120
    fps: float = 30.0
    seed: int = 0
    board_style: str = "chalkboard"
    noise_sigma: float = 0.003  # std of per-frame Gaussian sensor noise (0 = noise free)
    edge_width: float = 1.0  # anti-aliasing ramp of the silhouette in pixels (0 = hard edge)
    instructor_height: float = 0.95  # figure height as a fraction of the frame height

    def __post_init__(self) -> None:
        for name in ("width", "height", "frame_count", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.width < 32 or self.height < 32:
            raise ValueError("width and height must be at least 32")
        if self.frame_count < 1:
            raise ValueError("frame_count must be at least 1")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not self.fps > 0:
            raise ValueError("fps must be positive")
        if not 0 <= self.noise_sigma <= 0.1:
            raise ValueError("noise_sigma must be in [0, 0.1]")
        if not 0 <= self.edge_width <= 4:
            raise ValueError("edge_width must be in [0, 4]")
        if not 0.3 <= self.instructor_height <= 1.2:
            raise ValueError("instructor_height must be in [0.3, 1.2]")
        if self.board_style not in ("chalkboard", "whiteboard"):
            raise ValueError("board_style must be 'chalkboard' or 'whiteboard'")


@dataclass(frozen=True)
class Illumination:
    gain: float = 1.0
    gradient: float = 0.0  # amplitude of the linear shading across the board
    angle: float = 0.0  # direction of the shading in radians


def illumination_field(shape: tuple[int, int], illumination: Illumination) -> np.ndarray:
    """Multiplicative illumination map L (float32 (H, W)); the frame is scaled by L."""
    h, w = shape
    x = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
    y = (np.arange(h, dtype=np.float32) + 0.5) / h - 0.5
    ramp = 2.0 * (x[None, :] * np.cos(illumination.angle) + y[:, None] * np.sin(illumination.angle))
    return (illumination.gain * (1.0 + illumination.gradient * ramp)).astype(np.float32)


@dataclass(frozen=True)
class FrameSpec:
    index: int
    phase: str
    pose: Pose | None  # None: the instructor is not in the scene
    visible: frozenset
    illumination: Illumination


@dataclass
class Plan:
    scenario: str
    config: SyntheticConfig
    board: BoardModel
    specs: list[FrameSpec]
    contrast: float | None
    # Optional instructor renderer (pose, (H, W)) -> (alpha, premultiplied RGB, info); None = procedural figure.
    renderer: Callable | None = None


@dataclass
class SyntheticFrame:
    index: int
    frame: np.ndarray  # float32 (H, W, 3)
    mask: np.ndarray  # bool (H, W), True = instructor
    board: np.ndarray  # float32 (H, W, 3), clean board of this frame at nominal illumination
    state: int  # board state id
    metadata: dict


def _smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _split(total: int, fractions) -> list[int]:
    bounds = [0] + [int(round(c * total)) for c in np.cumsum(fractions)]
    bounds[-1] = total
    return [b - a for a, b in zip(bounds[:-1], bounds[1:])]


class _Timeline:
    """Builds FrameSpecs phase by phase while tracking the body position and visible strokes."""

    def __init__(self, config: SyntheticConfig, board: BoardModel, visible: set[int]):
        self.config, self.board, self.visible = config, board, set(visible)
        self.h = config.instructor_height * config.height
        self.x: float | None = None
        self.walk_phase = 0.0
        self.specs: list[FrameSpec] = []

    def _pose(self, x, **kw) -> Pose:
        return Pose(x=float(x), feet_y=0.99 * self.config.height, height=self.h, **kw)

    def _emit(self, phase: str, pose: Pose | None) -> None:
        self.specs.append(FrameSpec(len(self.specs), phase, pose, frozenset(self.visible), Illumination()))

    def place_near(self, point) -> None:
        self.x = float(np.clip(point[0] - 0.2 * self.h, 0.05 * self.config.width, 0.95 * self.config.width))

    def follow(self, xs, phase: str) -> None:
        for x in xs:
            if self.x is not None:
                self.walk_phase += abs(x - self.x) * 2 * np.pi / (0.9 * self.h)
            self.x = float(x)
            self._emit(phase, self._pose(x, walk_phase=self.walk_phase, walk_amount=1.0,
                                         lean=0.012 * np.sin(self.walk_phase)))

    def walk(self, n: int, x_to: float, phase: str) -> None:
        if n > 0:
            self.follow(self.x + (x_to - self.x) * np.arange(1, n + 1) / n, phase)
        else:
            self.x = float(x_to)

    def idle(self, n: int, phase: str, *, point: bool = False) -> None:
        for _ in range(max(n, 0)):
            hand = None
            if point:
                hand = (self.x + 0.26 * self.h, 0.99 * self.config.height - 0.92 * self.h)
            self._emit(phase, self._pose(self.x, right_hand=hand))

    def absent(self, n: int, phase: str = "absent") -> None:
        for _ in range(max(n, 0)):
            self._emit(phase, None)

    def _follow_tip(self, tip, k: int, ramp: int, tool: str, phase: str) -> None:
        width = self.config.width
        target = float(np.clip(tip[0] - 0.2 * self.h, 0.05 * width, 0.95 * width))
        self.x += float(np.clip(target - self.x, -0.05 * width, 0.05 * width))
        base = self._pose(self.x)
        w = _smoothstep(k / ramp)
        rest = idle_hand(base, +1)
        hand = rest + w * (np.asarray(tip, np.float64) - rest)
        self._emit(phase, self._pose(self.x, right_hand=(float(hand[0]), float(hand[1])), tool=tool))

    def write(self, n: int, groups: list[int], phase: str = "writing") -> None:
        ids = [sid for g in groups for sid in self.board.groups[g].stroke_ids]
        if not ids or n <= 0:
            self.idle(n, phase)
            return
        starts, ends = self.board.stroke_starts[ids], self.board.stroke_ends[ids]
        count, ramp = len(ids), max(1, int(np.ceil(0.2 * n)))
        for k in range(1, n + 1):
            s = count * k / n
            done = min(int(np.floor(s)), count)
            self.visible.update(ids[:done])
            if done >= count:
                tip = ends[-1]
            else:
                prev = ends[done - 1] if done > 0 else starts[0]
                tip = prev + (ends[done] - prev) * (s - done)
            self._follow_tip(tip, k, ramp, "chalk", phase)

    def eraser_rows(self, groups: list[int]):
        rows = sorted(groups, key=lambda g: self.board.groups[g].bbox[1])
        boxes = [self.board.groups[g].bbox for g in rows]
        xa, xb = min(b[0] for b in boxes), max(b[2] for b in boxes)
        return xa, xb, [(b[1] + b[3]) / 2 for b in boxes]

    def erase(self, n: int, groups: list[int], phase: str = "erasing") -> None:
        ids = np.array([sid for g in groups for sid in self.board.groups[g].stroke_ids], dtype=int)
        if len(ids) == 0 or n <= 0:
            self.idle(n, phase)
            return
        xa, xb, row_y = self.eraser_rows(groups)
        rows = len(row_y)
        rx, ry = 0.05 * self.config.width, 0.075 * self.config.height
        centers = self.board.stroke_centers[ids]
        remaining = np.ones(len(ids), bool)

        def position(u):
            u = min(max(u, 0.0), 1.0)
            r = min(int(u * rows), rows - 1)
            f = u * rows - r
            return (xa + (xb - xa) * f if r % 2 == 0 else xb - (xb - xa) * f), row_y[r]

        subs = int(np.ceil(rows * (xb - xa) / n / (0.5 * rx))) + 1
        ramp = max(1, int(np.ceil(0.2 * n)))
        for k in range(1, n + 1):
            for m in range(1, subs + 1):
                ex, ey = position((k - 1 + m / subs) / n)
                hit = remaining & (np.abs(centers[:, 0] - ex) <= rx) & (np.abs(centers[:, 1] - ey) <= ry)
                self.visible.difference_update(int(i) for i in ids[hit])
                remaining &= ~hit
            self._follow_tip(position(k / n), k, ramp, "eraser", phase)


def build_plan(scenario: str, config: SyntheticConfig | None = None) -> Plan:
    """Per-frame instructor poses, visible strokes and illumination for a scenario."""
    config = config or SyntheticConfig()
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    board = build_board(config.width, config.height, config.board_style, np.random.default_rng([config.seed, 0]))
    rng = np.random.default_rng([config.seed, 1, SCENARIOS.index(scenario)])
    n, width, height = config.frame_count, config.width, config.height
    equations = board.group_ids(kind="equation")
    plot = board.group_ids(kind="diagram")
    static = board.group_ids(kind="static")
    all_ids = {sid for g in board.groups for sid in g.stroke_ids}
    pre_written = {sid for g in static + equations[:1] for sid in board.groups[g].stroke_ids}
    contrast = LOW_CONTRAST if scenario == "low_contrast" else None

    def timeline(visible):
        return _Timeline(config, board, visible)

    if scenario in ("moving", "low_contrast", "illumination"):
        tl = timeline(all_ids)
        u = np.arange(n) / max(n - 1, 1)
        xs = width * (0.5 + 0.3 * np.sin(2 * np.pi * (u + rng.uniform())))
        tl.x = float(xs[0])
        tl.follow(xs, "moving")
    elif scenario == "stationary":
        tl = timeline(all_ids)
        enter, hold = _split(n, [0.15, 0.85])
        stand = float(rng.uniform(0.25, 0.7) * width)
        tl.x = -0.3 * tl.h if enter else stand
        tl.walk(enter, stand, "enter")
        tl.idle(hold, "stationary", point=True)
    elif scenario == "leaving":
        tl = timeline(all_ids)
        stand, walk_out, away = _split(n, [0.25, 0.35, 0.40])
        tl.x = 0.3 * width
        tl.idle(stand, "standing")
        tl.walk(walk_out, width + 0.3 * tl.h + 0.05 * width, "leaving")
        tl.absent(away)
    elif scenario == "writing":
        tl = timeline(pre_written)
        tl.place_near(board.stroke_starts[board.groups[equations[1]].stroke_ids[0]])
        before, write, after = _split(n, [0.12, 0.76, 0.12])
        tl.idle(before, "standing")
        tl.write(write, equations[1:] + plot)
        tl.idle(after, "standing")
    elif scenario == "erasing":
        tl = timeline(all_ids)
        xa, _, row_y = tl.eraser_rows(equations)
        tl.place_near((xa, row_y[0]))
        before, erase, after = _split(n, [0.12, 0.76, 0.12])
        tl.idle(before, "standing")
        tl.erase(erase, equations)
        tl.idle(after, "standing")
    else:  # lecture
        tl = timeline(pre_written)
        first_tip = board.stroke_starts[board.groups[equations[1]].stroke_ids[0]]
        enter, write, point, erase, stand, leave, away = _split(n, [0.08, 0.36, 0.12, 0.22, 0.05, 0.10, 0.07])
        tl.x = -0.3 * tl.h
        tl.walk(enter, float(np.clip(first_tip[0] - 0.2 * tl.h, 0.05 * width, 0.95 * width)), "enter")
        tl.write(write, equations[1:] + plot)
        tl.idle(point, "pointing", point=True)
        tl.erase(erase, equations)
        tl.idle(stand, "standing")
        exit_x = width + 0.3 * tl.h + 0.05 * width if tl.x > width / 2 else -0.3 * tl.h - 0.05 * width
        tl.walk(leave, exit_x, "leaving")
        tl.absent(away)

    specs = tl.specs
    if scenario == "illumination":
        specs = []
        for spec in tl.specs:
            t = spec.index / max(n - 1, 1)
            gain = 1.0 + 0.08 * np.sin(2 * np.pi * 2 * t) - (0.12 if t >= 0.55 else 0.0)
            specs.append(replace(spec, illumination=Illumination(float(gain), 0.12, float(np.pi * t))))
    return Plan(scenario, config, board, specs, contrast)


def iter_synthetic_frames(plan: Plan) -> Iterator[SyntheticFrame]:
    """Render the frames of a plan lazily (one frame in memory at a time)."""
    config, board = plan.config, plan.board
    shape = (config.height, config.width)
    palette = make_palette(board.base.mean(axis=(0, 1)), plan.contrast)
    state_ids: dict[frozenset, int] = {}
    current_key, current_board, previous_state = None, None, None
    for spec in plan.specs:
        if spec.visible not in state_ids:
            state_ids[spec.visible] = len(state_ids)
        if spec.visible != current_key:
            current_key, current_board = spec.visible, board.render(spec.visible)
        state = state_ids[spec.visible]
        if spec.pose is None:
            alpha = np.zeros(shape, np.float32)
            premultiplied = np.zeros(shape + (3,), np.float32)
            info = None
        else:
            alpha, premultiplied, info = (render_instructor(spec.pose, shape, palette, config.edge_width)
                                          if plan.renderer is None else plan.renderer(spec.pose, shape))
        mask = alpha > 0
        light = illumination_field(shape, spec.illumination)
        composite = (current_board * (1.0 - alpha[..., None]) + premultiplied) * light[..., None]
        if config.noise_sigma > 0:
            noise = np.random.default_rng([config.seed, 2, spec.index]).normal(0.0, config.noise_sigma, composite.shape)
            composite = composite + noise.astype(np.float32)
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        tip = None if info is None or info["tool_tip"] is None else info["tool_tip"]
        metadata = {
            "index": spec.index,
            "time_seconds": spec.index / config.fps,
            "phase": spec.phase,
            "board_state": state,
            "board_changed": previous_state is not None and state != previous_state,
            "visible_stroke_count": len(spec.visible),
            "instructor_in_scene": spec.pose is not None,
            "instructor_visible": bool(mask.any()),
            "mask_area_ratio": float(mask.mean()),
            "mask_bbox": None if not len(rows) else [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1],
            "instructor_x": None if spec.pose is None else float(spec.pose.x),
            "tool": "none" if spec.pose is None else spec.pose.tool,
            "tool_tip": None if tip is None else [float(tip[0]), float(tip[1])],
            "hand_reach_clamped": None if info is None else bool(any(info["clamped"].values())),
            "illumination_gain": spec.illumination.gain,
            "illumination_gradient": spec.illumination.gradient,
            "illumination_angle": spec.illumination.angle,
        }
        previous_state = state
        yield SyntheticFrame(spec.index, quantize(composite), mask, current_board, state, metadata)


CSV_COLUMNS = (
    "index", "time_seconds", "phase", "board_state", "board_changed", "visible_stroke_count",
    "instructor_in_scene", "instructor_visible", "mask_area_ratio", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
    "instructor_x", "tool", "tool_tip_x", "tool_tip_y", "hand_reach_clamped",
    "illumination_gain", "illumination_gradient", "illumination_angle", "frame_file", "mask_file",
)
FRAME_FILE, MASK_FILE, STATE_FILE = "frames/frame_{:04d}.png", "masks/mask_{:04d}.png", "board_states/state_{:03d}.png"


def _csv_row(meta: dict) -> dict:
    bbox = meta["mask_bbox"] or [None] * 4
    tip = meta["tool_tip"] or [None, None]
    row = {k: meta.get(k) for k in CSV_COLUMNS}
    row.update(bbox_x0=bbox[0], bbox_y0=bbox[1], bbox_x1=bbox[2], bbox_y1=bbox[3], tool_tip_x=tip[0], tool_tip_y=tip[1],
               frame_file=FRAME_FILE.format(meta["index"]), mask_file=MASK_FILE.format(meta["index"]))
    return row


def save_sequence(scenario: str, config: SyntheticConfig, out_dir: str | Path, *, video: bool = False,
                  force: bool = False) -> dict:
    """Write one scenario to ``out_dir`` and return its metadata dictionary.

    Layout: frames/, masks/ (0/255 PNG), board_states/, board_initial.png, board_final.png,
    metadata.json, frames.csv and optionally lecture.mp4. Existing files are never
    deleted; a non-empty directory is refused unless ``force`` (which overwrites).
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} is not empty; choose another directory or pass force=True")
    plan = build_plan(scenario, config)
    return save_plan(plan, out, description=DESCRIPTIONS[scenario], config_dict=asdict(config), video=video, force=True)


def save_plan(plan: Plan, out_dir: str | Path, *, description: str, config_dict: dict,
              schema_version: int = SCHEMA_VERSION, extra: dict | None = None, video: bool = False,
              force: bool = False) -> dict:
    """Render a plan sequentially and write it in the layout described in ``save_sequence``.

    ``config_dict`` is stored as ``metadata["config"]`` and must contain width, height, fps,
    frame_count and seed (the keys used by ``SyntheticSequence``). ``extra`` entries are added
    to the metadata before the per-frame list; V1 passes none, so its files are unchanged.
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} is not empty; choose another directory or pass force=True")
    config = plan.config
    frames_metadata, states, segments = [], {}, []
    first_board = last_board = None
    seen = None
    for item in iter_synthetic_frames(plan):
        io.write_image(out / FRAME_FILE.format(item.index), item.frame)
        io.write_image(out / MASK_FILE.format(item.index), item.mask.astype(np.float32))
        if item.state not in states:
            states[item.state] = {"id": item.state, "file": STATE_FILE.format(item.state),
                                  "visible_stroke_count": item.metadata["visible_stroke_count"]}
            io.write_image(out / states[item.state]["file"], item.board)
        if not segments or segments[-1]["board_state"] != item.state:
            if segments:
                segments[-1]["observable_ratio"] = float(seen.mean())
            segments.append({"board_state": item.state, "first_frame": item.index, "last_frame": item.index})
            seen = ~item.mask
        else:
            segments[-1]["last_frame"] = item.index
            seen |= ~item.mask
        first_board = item.board if first_board is None else first_board
        last_board = item.board
        frames_metadata.append(item.metadata)
    segments[-1]["observable_ratio"] = float(seen.mean())
    io.write_image(out / "board_initial.png", first_board)
    io.write_image(out / "board_final.png", last_board)

    metadata = {
        "schema_version": schema_version,
        "scenario": plan.scenario,
        "description": description,
        "config": config_dict,
        "instructor_contrast": 1.0 if plan.contrast is None else plan.contrast,
        "conventions": {
            "image": "float32 RGB in [0, 1], stored as 8-bit PNG (exact round trip)",
            "mask": "bool (H, W), True = instructor; mask = (instructor alpha > 0), PNG value 255",
            "board": "clean board at nominal illumination for the frame's board_state",
            "frame": "quantize((board * (1 - alpha) + instructor) * illumination + noise)",
        },
        "files": {"frame": FRAME_FILE, "mask": MASK_FILE, "board_state": STATE_FILE},
        "groups": [{"name": g.name, "kind": g.kind, "stroke_count": len(g.stroke_ids)} for g in plan.board.groups],
        "board_states": list(states.values()),
        "board_segments": segments,
        **(extra or {}),
        "frames": frames_metadata,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with open(out / "frames.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(_csv_row(m) for m in frames_metadata)
    if video:
        io.write_video(out / "lecture.mp4",
                       (io.read_image(out / FRAME_FILE.format(i)) for i in range(config.frame_count)), config.fps)
    return metadata


class SyntheticSequence:
    """Reader for a saved scenario, usable as input and ground truth for evaluation.

    ``iter_frames`` and ``frame_reader`` follow the ``io.iter_frames`` /
    ``OfflineInstructorMasker`` conventions, so a sequence can drive the Stage 3 pipeline.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "metadata.json").read_text())
        config = self.metadata["config"]
        self.width, self.height = config["width"], config["height"]
        self.fps, self.frame_count = config["fps"], config["frame_count"]

    def _path(self, kind: str, index: int) -> Path:
        if not 0 <= index < self.frame_count:
            raise IndexError(f"frame index {index} out of range")
        return self.directory / self.metadata["files"][kind].format(index)

    def frame(self, index: int) -> np.ndarray:
        return io.read_image(self._path("frame", index))

    def mask(self, index: int) -> np.ndarray:
        return io.read_image(self._path("mask", index))[..., 0] > 0.5

    def board_state(self, index: int) -> int:
        return self.metadata["frames"][index]["board_state"]

    def board(self, index: int) -> np.ndarray:
        state = self.metadata["board_states"][self.board_state(index)]
        return io.read_image(self.directory / state["file"])

    def frame_reader(self, index: int) -> tuple[int, np.ndarray]:
        return index, self.frame(index)

    def iter_frames(self, step: int = 1, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        for index in range(start, self.frame_count if stop is None else min(stop, self.frame_count), step):
            yield index, self.frame(index)

    def observable_mask(self, segment: int = -1) -> np.ndarray:
        """Pixels unoccluded in at least one frame of a board segment (default: the last).

        This is the part of that board state a perfect reconstruction can recover.
        """
        info = self.metadata["board_segments"][segment]
        seen = np.zeros((self.height, self.width), bool)
        for index in range(info["first_frame"], info["last_frame"] + 1):
            seen |= ~self.mask(index)
        return seen


def load_sequence(directory: str | Path) -> SyntheticSequence:
    return SyntheticSequence(directory)
