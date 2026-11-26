"""Photographic instructor sprites: RGB + alpha PNG pairs with exact ground-truth masks.

A sprite directory contains

    rgb.png      straight (not premultiplied) RGB of the person
    alpha.png    8-bit alpha matte (grey PNG; 0 = transparent)
    SOURCE.json  provenance: title, author, license, url, redistributable, alpha_provenance, ...

``io.read_image`` drops PNG alpha channels, so RGB and alpha are separate files.

Exactness: a sprite is resized once per sequence (area resampling of premultiplied RGB and of
alpha, then alpha is rounded to the 8-bit grid) and is then placed at integer pixel offsets, so
no frame resamples it. The renderer returns that alpha; the compositor blends with it and the
ground-truth mask is ``alpha > 0`` of the same array. Premultiplied RGB is zero wherever the
alpha is zero, so every pixel outside the mask is untouched.

Alpha provenance policy: the matte defines the ground truth, so its origin is recorded. Mattes
predicted by a segmentation model are rejected unless a person has reviewed them
(``"alpha_reviewed": true``). Predictions of this project's InstructorMasker must never be used.
``generator_supplied`` marks an alpha produced together with the RGB by the same image generator
(no real person exists behind it, so the matte defines the synthetic person); such sprites must be
marked ``model_generated`` and not ``photographic``, and they still have to pass the quality checks.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.core import components
from synthetic_assets import REPO_ROOT, area_resize
from synthetic_board import quantize
from synthetic_instructor import BASE_PALETTE, Pose, make_palette, render_instructor

ALPHA_PROVENANCE = ("manual", "author_supplied", "chroma_key", "synthetic_fixture", "model_prediction",
                    "generator_supplied")
REQUIRED_SOURCE_FIELDS = ("name", "title", "author", "license", "url", "redistributable", "alpha_provenance")


@dataclass(frozen=True)
class SpriteSource:
    name: str
    title: str
    author: str
    license: str
    url: str
    redistributable: bool
    alpha_provenance: str
    alpha_reviewed: bool = False
    photographic: bool = True
    person_height_m: float = 1.75
    facing: int = 0  # direction the person faces in the image: -1 left, +1 right, 0 frontal
    notes: str = ""
    model_generated: bool = False  # True: the person is produced by an image-generation model
    source_type: str = ""  # e.g. "AI-generated photorealistic image"
    pose: str = ""  # pose name inside a sprite set, e.g. "standing"
    alpha_processing: tuple = ()  # ordered, deterministic steps applied to the supplied alpha

    def __post_init__(self) -> None:
        for name in ("name", "title", "author", "license", "url"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"SOURCE.json field {name!r} must be a non-empty string")
        if self.alpha_provenance not in ALPHA_PROVENANCE:
            raise ValueError(f"alpha_provenance must be one of {ALPHA_PROVENANCE}")
        if self.alpha_provenance == "model_prediction" and not self.alpha_reviewed:
            raise ValueError("a model-predicted alpha matte must be reviewed by a person (alpha_reviewed: true)")
        if self.alpha_provenance == "synthetic_fixture" and self.photographic:
            raise ValueError("a synthetic fixture cannot be marked as photographic")
        if self.alpha_provenance == "generator_supplied" and not self.model_generated:
            raise ValueError("a generator-supplied alpha requires model_generated: true")
        if self.model_generated and self.photographic:
            raise ValueError("a model-generated image cannot be marked as photographic")
        if self.facing not in (-1, 0, 1):
            raise ValueError("facing must be -1, 0 or 1")
        if not 1.0 <= self.person_height_m <= 2.3:
            raise ValueError("person_height_m must be between 1.0 and 2.3")
        object.__setattr__(self, "alpha_processing", tuple(self.alpha_processing))

    def to_dict(self) -> dict:
        """JSON form; the optional generator fields are omitted at their defaults (older files unchanged)."""
        data = asdict(self)
        for name in ("model_generated", "source_type", "pose", "alpha_processing"):
            if data[name] == SpriteSource.__dataclass_fields__[name].default:
                data.pop(name)
        if "alpha_processing" in data:
            data["alpha_processing"] = list(data["alpha_processing"])
        return data


@dataclass
class Sprite:
    rgb: np.ndarray  # float32 (H, W, 3), straight colour
    alpha: np.ndarray  # float32 (H, W) on the 8-bit grid
    source: SpriteSource
    directory: str = ""
    sha256: dict = field(default_factory=dict)

    @property
    def mask(self) -> np.ndarray:
        return self.alpha > 0


def _check_pair(rgb: np.ndarray, alpha: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or alpha.shape != rgb.shape[:2]:
        raise ValueError(f"RGB {rgb.shape} and alpha {alpha.shape} are not aligned")
    if rgb.dtype != np.float32 or alpha.dtype != np.float32:
        raise TypeError("sprite RGB and alpha must be float32")
    if not (0 <= float(alpha.min()) and float(alpha.max()) <= 1 and 0 <= float(rgb.min()) and float(rgb.max()) <= 1):
        raise ValueError("sprite values must be in [0, 1]")
    if not np.array_equal(alpha, quantize(alpha)):
        raise ValueError("alpha must lie on the 8-bit grid")
    if not alpha.any():
        raise ValueError("alpha is empty")


def save_sprite(directory: str | Path, rgb: np.ndarray, alpha: np.ndarray, source: SpriteSource) -> Path:
    """Write rgb.png, alpha.png and SOURCE.json (alpha is rounded to the 8-bit grid first)."""
    alpha = quantize(alpha)
    rgb = quantize(np.where(alpha[..., None] > 0, rgb, 0.0).astype(np.float32))
    _check_pair(rgb, alpha)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    io.write_image(out / "rgb.png", rgb)
    io.write_image(out / "alpha.png", alpha)
    (out / "SOURCE.json").write_text(json.dumps(source.to_dict(), indent=2) + "\n")
    return out


def load_sprite(directory: str | Path) -> Sprite:
    """Load and validate a sprite directory (provenance, alignment, value range, 8-bit alpha)."""
    path = Path(directory)
    if not path.is_absolute():
        path = REPO_ROOT / path
    source_file = path / "SOURCE.json"
    if not source_file.is_file():
        raise FileNotFoundError(f"{source_file} is missing; every sprite needs provenance and a license")
    data = json.loads(source_file.read_text())
    missing = [k for k in REQUIRED_SOURCE_FIELDS if k not in data]
    if missing:
        raise ValueError(f"SOURCE.json is missing {missing}")
    source = SpriteSource(**data)
    rgb = io.read_image(path / "rgb.png")
    alpha3 = io.read_image(path / "alpha.png")
    if not (np.array_equal(alpha3[..., 0], alpha3[..., 1]) and np.array_equal(alpha3[..., 0], alpha3[..., 2])):
        raise ValueError("alpha.png must be a grey image")
    alpha = np.ascontiguousarray(alpha3[..., 0])
    _check_pair(rgb, alpha)
    digests = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in ("rgb.png", "alpha.png")}
    try:
        shown = str(path.relative_to(REPO_ROOT))
    except ValueError:
        shown = str(path)
    return Sprite(rgb, alpha, source, shown, digests)


def sprite_quality(sprite: Sprite) -> dict:
    """Boundary/shape statistics of the matte (reported; fragments are rejected by ``check_quality``)."""
    mask = sprite.mask
    labels, n = components.label(mask, 8)
    areas = components.areas(labels, n)[1:]
    filled = components.fill_holes(mask)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    semi = mask & (sprite.alpha < 1)
    return {
        "size": [int(mask.shape[1]), int(mask.shape[0])],
        "bbox": [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1],
        "mask_pixels": int(mask.sum()),
        "components": int(n),
        "largest_component_fraction": float(areas.max() / areas.sum()),
        "hole_pixels": int(filled.sum() - mask.sum()),
        "semi_transparent_fraction": float(semi.sum() / mask.sum()),
        "touches_image_border": bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()),
    }


def check_quality(quality: dict, min_largest_fraction: float = 0.99) -> None:
    """Reject mattes with detached fragments or cut-off people (a clean sprite is one silhouette)."""
    if quality["largest_component_fraction"] < min_largest_fraction:
        raise ValueError(f"matte has detached fragments (largest component {quality['largest_component_fraction']:.3f})")
    if quality["touches_image_border"]:
        raise ValueError("the person touches the sprite image border (cut off); add transparent padding")


@dataclass
class PreparedSprite:
    alpha: np.ndarray  # float32 (h, w) on the 8-bit grid
    premultiplied: np.ndarray  # float32 (h, w, 3), zero where alpha is zero, <= alpha
    anchor_x: float  # alpha-weighted mean column
    foot_row: int  # one past the lowest row with alpha > 0
    height_px: int  # rows from the top of the silhouette to foot_row


def _silhouette_box(sprite: Sprite) -> tuple[int, int, int, int]:
    rows, cols = np.flatnonzero(sprite.mask.any(axis=1)), np.flatnonzero(sprite.mask.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def prepare_sprite(sprite: Sprite, height_px: int | None = None, mirror: bool = False, *,
                   scale: float | None = None, anchor_band: tuple[float, float] | None = None) -> PreparedSprite:
    """Resize the silhouette once (area resampling) and optionally mirror it.

    Give either ``height_px`` (silhouette height in output rows) or ``scale`` (output pixels per
    sprite pixel; used to give several poses of one person the same scale). ``anchor_x`` is the
    alpha-weighted column of the whole silhouette, or of the rows in ``anchor_band`` (fractions of
    the silhouette height from the top, e.g. (0.65, 1.0) = legs and feet) so that poses with
    different arms share a stable horizontal reference.
    """
    if (height_px is None) == (scale is None):
        raise ValueError("give exactly one of height_px and scale")
    y0, y1, x0, x1 = _silhouette_box(sprite)
    if scale is None:
        if height_px < 4:
            raise ValueError("height_px must be at least 4")
        scale = height_px / (y1 - y0)
        out_h = height_px
    else:
        if not scale > 0:
            raise ValueError("scale must be positive")
        out_h = max(4, int(round((y1 - y0) * scale)))
    alpha = sprite.alpha[y0:y1, x0:x1]
    premultiplied = sprite.rgb[y0:y1, x0:x1] * alpha[..., None]
    out_w = max(1, int(round((x1 - x0) * scale)))
    alpha_r = quantize(area_resize(alpha[..., None], out_h, out_w)[..., 0])
    premultiplied_r = area_resize(premultiplied, out_h, out_w)
    premultiplied_r = np.minimum(np.clip(premultiplied_r, 0.0, None), alpha_r[..., None])
    premultiplied_r[alpha_r == 0] = 0.0
    if mirror:
        alpha_r, premultiplied_r = alpha_r[:, ::-1], premultiplied_r[:, ::-1]
    alpha_r = np.ascontiguousarray(alpha_r, dtype=np.float32)
    premultiplied_r = np.ascontiguousarray(premultiplied_r, dtype=np.float32)
    mask = alpha_r > 0
    rows = np.flatnonzero(mask.any(axis=1))
    band = alpha_r
    if anchor_band is not None:
        lo, hi = anchor_band
        if not 0 <= lo < hi <= 1:
            raise ValueError("anchor_band must satisfy 0 <= lo < hi <= 1")
        top, span = int(rows[0]), int(rows[-1] + 1 - rows[0])
        band = alpha_r[top + int(np.floor(lo * span)):top + max(int(np.ceil(hi * span)), int(np.floor(lo * span)) + 1)]
    weights = band.sum(axis=0)
    anchor_x = float((weights * np.arange(out_w)).sum() / weights.sum())
    return PreparedSprite(alpha_r, premultiplied_r, anchor_x, int(rows[-1]) + 1, int(rows[-1] + 1 - rows[0]))


class SpriteRenderer:
    """Instructor renderer for ``Plan.renderer``: integer placement of a prepared sprite.

    ``pose.x`` is the anchor column (see ``prepare_sprite``) and ``pose.feet_y`` the row just below
    the feet. ``flip`` is "auto" (face the walking direction ``pose.facing``), "none" or "always".
    """

    def __init__(self, sprite: Sprite, height_px: int | None, flip: str = "auto", *, scale: float | None = None,
                 anchor_band: tuple[float, float] | None = None):
        if flip not in ("auto", "none", "always"):
            raise ValueError("flip must be 'auto', 'none' or 'always'")
        self.sprite, self.flip = sprite, flip
        self.normal = prepare_sprite(sprite, height_px, mirror=False, scale=scale, anchor_band=anchor_band)
        self.mirrored = prepare_sprite(sprite, height_px, mirror=True, scale=scale, anchor_band=anchor_band)

    def mirrored_for(self, pose: Pose) -> bool:
        if self.flip == "always":
            return True
        if self.flip == "none" or self.sprite.source.facing == 0 or pose.facing == 0:
            return False
        return pose.facing != self.sprite.source.facing

    def placement(self, pose: Pose) -> tuple[PreparedSprite, int, int]:
        prepared = self.mirrored if self.mirrored_for(pose) else self.normal
        x0 = int(np.floor(pose.x - prepared.anchor_x + 0.5))
        y0 = int(np.floor(pose.feet_y - prepared.foot_row + 0.5))
        return prepared, x0, y0

    def __call__(self, pose: Pose, shape: tuple[int, int]):
        h, w = shape
        prepared, x0, y0 = self.placement(pose)
        ph, pw = prepared.alpha.shape
        alpha = np.zeros(shape, np.float32)
        premultiplied = np.zeros((h, w, 3), np.float32)
        sy0, sy1 = max(0, -y0), min(ph, h - y0)
        sx0, sx1 = max(0, -x0), min(pw, w - x0)
        if sy0 < sy1 and sx0 < sx1:
            alpha[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = prepared.alpha[sy0:sy1, sx0:sx1]
            premultiplied[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = prepared.premultiplied[sy0:sy1, sx0:sx1]
        info = {"hands": {}, "clamped": {}, "tool_tip": None, "mirrored": self.mirrored_for(pose),
                "offset": (x0, y0)}
        return alpha, premultiplied, info


DEFAULT_POSE = "standing"
LEG_ANCHOR_BAND = (0.4, 1.0)  # hips to feet: unaffected by arm gestures; smallest body shift between poses


def is_sprite_set(directory: str | Path) -> bool:
    """True if ``directory`` holds pose sub-directories (each with SOURCE.json) instead of one sprite."""
    path = Path(directory) if Path(directory).is_absolute() else REPO_ROOT / directory
    return not (path / "SOURCE.json").is_file() and any((p / "SOURCE.json").is_file() for p in path.iterdir() if p.is_dir())


def load_sprite_set(directory: str | Path) -> dict[str, Sprite]:
    """Load every pose sub-directory of a sprite set, keyed by sub-directory name (sorted)."""
    path = Path(directory) if Path(directory).is_absolute() else REPO_ROOT / directory
    poses = {p.name: load_sprite(p) for p in sorted(path.iterdir()) if p.is_dir() and (p / "SOURCE.json").is_file()}
    if DEFAULT_POSE not in poses:
        raise ValueError(f"a sprite set needs a {DEFAULT_POSE!r} pose; found {sorted(poses)}")
    return poses


class MultiPoseRenderer:
    """Several poses of one person with one common scale, feet line and leg-based anchor.

    The scale is fixed by the reference pose (``standing``): its silhouette height is ``height_px``.
    Every other pose uses the same pixels-per-sprite-pixel factor, so the person keeps its size when
    the pose changes; feet are placed on ``pose.feet_y`` and the lower-body centroid on ``pose.x``, so pose
    switches keep the body in place (residual shifts come from the different body turn of each pose). ``pose.sprite_pose`` selects the pose (unknown or empty names use
    the reference pose).
    """

    def __init__(self, sprites: dict[str, Sprite], height_px: int, flip: str = "auto",
                 anchor_band: tuple[float, float] = LEG_ANCHOR_BAND):
        if DEFAULT_POSE not in sprites:
            raise ValueError(f"the reference pose {DEFAULT_POSE!r} is required")
        y0, y1, _, _ = _silhouette_box(sprites[DEFAULT_POSE])
        self.scale = height_px / (y1 - y0)
        self.renderers = {name: SpriteRenderer(s, None, flip, scale=self.scale, anchor_band=anchor_band)
                          for name, s in sprites.items()}

    def pose_name(self, pose: Pose) -> str:
        return pose.sprite_pose if pose.sprite_pose in self.renderers else DEFAULT_POSE

    def placement(self, pose: Pose):
        return self.renderers[self.pose_name(pose)].placement(pose)

    def mirrored_for(self, pose: Pose) -> bool:
        return self.renderers[self.pose_name(pose)].mirrored_for(pose)

    def __call__(self, pose: Pose, shape: tuple[int, int]):
        name = self.pose_name(pose)
        alpha, premultiplied, info = self.renderers[name](pose, shape)
        info["sprite_pose"] = name
        return alpha, premultiplied, info


def make_procedural_fixture(height_px: int = 720) -> tuple[np.ndarray, np.ndarray, SpriteSource]:
    """A controlled, NON-photographic sprite: the V1 figure rendered on a transparent canvas.

    It exercises the sprite pipeline end to end (soft anti-aliased edges, arms with holes).
    """
    width = int(round(0.5 * height_px))
    pad = max(4, height_px // 20)
    shape = (height_px + 2 * pad, width + 2 * pad)
    pose = Pose(x=shape[1] / 2, feet_y=pad + height_px, height=height_px * 0.97)
    palette = make_palette(np.array(BASE_PALETTE["shirt"]), None)
    alpha, premultiplied, _ = render_instructor(pose, shape, palette, edge_width=1.5)
    alpha = quantize(alpha)
    rgb = np.where(alpha[..., None] > 0, premultiplied / np.maximum(alpha, 1e-6)[..., None], 0.0)
    source = SpriteSource(
        name="fixture_procedural_figure", title="Procedural figure rendered on a transparent canvas",
        author="Generated by experiments/jiwon/synthetic_sprites.py", license="Project-generated (no third-party content)",
        url="local://experiments/jiwon/synthetic_sprites.py", redistributable=True, alpha_provenance="synthetic_fixture",
        photographic=False, person_height_m=1.75, facing=0,
        notes="Controlled test fixture. It is NOT a photograph; do not report photographic-realism results with it.")
    return np.clip(rgb, 0, 1).astype(np.float32), alpha, source
