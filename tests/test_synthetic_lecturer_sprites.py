"""Multi-pose AI lecturer sprites: provenance rules, PNG decoding, alpha clean-up, pose switching.

Core tests use small synthetic RGBA fixtures. Tests on the prepared lecturer sprites are skipped when
``data/synthetic_assets/lecturer_sprites`` is not present (the images are kept outside git).
"""

import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "jiwon"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import prepare_lecturer_sprites as pl  # noqa: E402
import synthetic_lecture as sl  # noqa: E402
import synthetic_lecture_v2 as v2  # noqa: E402
import synthetic_sprites as sp  # noqa: E402
from synthetic_board import quantize  # noqa: E402
from synthetic_instructor import Pose  # noqa: E402

from chalkboard_capture import io  # noqa: E402

LECTURER_SET = sp.REPO_ROOT / "data/synthetic_assets/lecturer_sprites"
HAVE_LECTURER = all((LECTURER_SET / p / "SOURCE.json").is_file() for p in pl.POSES)


def generated_source(pose, facing=0):
    return sp.SpriteSource(name=f"gen_{pose}", title="t", author="tests", license="test", url="local://t",
                           redistributable=False, alpha_provenance="generator_supplied", photographic=False,
                           model_generated=True, source_type="AI-generated photorealistic image", pose=pose,
                           facing=facing, alpha_processing=("step",))


def body(arm=None, height=60, width=40, shift=0):
    """Legs/torso block with an optional arm: 'right' (pointing) or 'up' (writing)."""
    a = np.zeros((height + 8, width), np.float32)
    a[4:4 + height, 14 + shift:24 + shift] = 1.0
    if arm == "right":
        a[14:18, 24 + shift:36] = 1.0
    elif arm == "up":
        a[2:20, 24 + shift:27 + shift] = 1.0
    rgb = np.zeros(a.shape + (3,), np.float32)
    rgb[a > 0] = [0.2, 0.3, 0.6]
    return rgb, a


@pytest.fixture
def sprite_set(tmp_path):
    root = tmp_path / "set"
    for pose, arm, facing in (("standing", None, 0), ("pointing", "right", 1), ("writing", "up", 1)):
        rgb, a = body(arm)
        sp.save_sprite(root / pose, rgb, a, generated_source(pose, facing))
    return root


def board(width=96, height=54):
    rng = np.random.default_rng(5)
    return v2.PhotoBoard(quantize(0.3 + 0.1 * rng.random((height, width, 3), dtype=np.float32)), {"name": "test"})


# --- Provenance ------------------------------------------------------------------------------

def test_generator_supplied_alpha_requires_a_non_photographic_model_generated_source():
    source = generated_source("standing")
    assert source.to_dict()["model_generated"] and source.to_dict()["alpha_processing"] == ["step"]
    for overrides, message in ((dict(model_generated=False), "model_generated"),
                               (dict(photographic=True), "photographic")):
        fields = {**generated_source("standing").to_dict(), **overrides}
        with pytest.raises(ValueError, match=message):
            sp.SpriteSource(**fields)


def test_optional_fields_are_omitted_for_older_sprites():
    old = sp.SpriteSource(name="f", title="t", author="a", license="l", url="u", redistributable=True,
                          alpha_provenance="synthetic_fixture", photographic=False)
    assert not {"model_generated", "source_type", "pose", "alpha_processing"} & set(old.to_dict())


# --- PNG decoding and alpha clean-up -----------------------------------------------------------

def _png(rgba: np.ndarray, filters) -> bytes:
    h, w, _ = rgba.shape
    raw = bytearray()
    prev = np.zeros(w * 4, np.int64)
    for y in range(h):
        line = rgba[y].reshape(-1).astype(np.int64)
        kind = filters[y % len(filters)]
        left = np.concatenate([np.zeros(4, np.int64), line[:-4]])
        up_left = np.concatenate([np.zeros(4, np.int64), prev[:-4]])
        if kind == 0:
            enc = line
        elif kind == 1:
            enc = line - left
        elif kind == 2:
            enc = line - prev
        elif kind == 3:
            enc = line - (left + prev) // 2
        else:
            p = left + prev - up_left
            pa, pb, pc = abs(p - left), abs(p - prev), abs(p - up_left)
            enc = line - np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, up_left))
        raw += bytes([kind]) + bytes((enc % 256).astype(np.uint8))
        prev = line

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


def test_png_decoder_handles_all_filter_types(tmp_path):
    rgba = np.random.default_rng(0).integers(0, 256, (9, 7, 4), dtype=np.uint8)
    path = tmp_path / "x.png"
    path.write_bytes(_png(rgba, [0, 1, 2, 3, 4]))
    decoded, chunks = pl.read_png_rgba(path)
    assert np.array_equal(decoded, rgba) and chunks == ["IHDR", "IDAT", "IEND"]
    assert np.array_equal(io.read_image(path), rgba[..., :3].astype(np.float32) / np.float32(255.0))
    corrupted = bytearray(path.read_bytes())
    corrupted[-20] ^= 0xFF
    path.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError):
        pl.read_png_rgba(path)


def test_clean_alpha_normalises_drops_faint_fringe_and_fragments():
    a = np.zeros((40, 40), np.uint8)
    a[5:35, 10:30] = 253  # body at the generator's opaque level
    a[5:35, 9] = 120  # soft edge, kept
    a[5:35, 30] = 10  # faint fringe, dropped
    a[2, 2] = 200  # detached speck, dropped
    a[38, 38] = 3  # invisible speck, dropped
    clean, stats = pl.clean_alpha(a)
    assert stats["white_level"] == 253 and stats["components_before"] == 2 and stats["fragments_removed"] == 1
    assert (clean[5:35, 10:30] == 1.0).all()
    assert np.allclose(clean[5:35, 9], quantize(np.full(30, 120 / 253, np.float32)))
    assert not clean[5:35, 30].any() and clean[2, 2] == 0 and clean[38, 38] == 0
    assert np.array_equal(clean, quantize(clean))
    labels, n = sp.components.label(clean > 0, 8)
    assert n == 1


def test_edge_colour_bias_detects_a_red_fringe():
    rgb = np.full((30, 30, 3), 0.2, np.float32)
    alpha = np.zeros((30, 30), np.float32)
    alpha[5:25, 5:25] = 1.0
    alpha[5:25, 25] = 0.5
    rgb[5:25, 25] = [0.6, 0.2, 0.2]
    bias = pl.edge_colour_bias(rgb, alpha, 0.1, 0.98)
    assert bias["pixels"] == 20 and bias["mean_signed"][0] == pytest.approx(0.4, abs=1e-4)


def test_hand_qa_crop_includes_tool_above_face_level():
    alpha = np.zeros((120, 100), np.float32)
    alpha[5:115, 25:50] = 1
    alpha[12:15, 50:85] = 1
    y0, y1, x0, x1 = pl.regions(alpha)["raised_or_right_hand"]
    assert y0 <= 13 < y1 and x0 <= 84 < x1


# --- Multi-pose rendering ------------------------------------------------------------------------

def test_sprite_set_loading_and_common_scale(sprite_set):
    assert sp.is_sprite_set(sprite_set) and not sp.is_sprite_set(sprite_set / "standing")
    sprites = sp.load_sprite_set(sprite_set)
    assert list(sprites) == ["pointing", "standing", "writing"]
    renderer = sp.MultiPoseRenderer(sprites, height_px=30)
    standing_h = renderer.renderers["standing"].normal.height_px
    assert standing_h == 30
    # Every pose uses the scale of the reference pose: the writing arm makes its silhouette taller.
    assert renderer.renderers["writing"].normal.height_px == round(62 * renderer.scale)
    assert renderer.renderers["pointing"].normal.height_px == standing_h


def test_sprite_set_without_standing_is_rejected(tmp_path):
    rgb, a = body()
    sp.save_sprite(tmp_path / "set" / "pointing", rgb, a, generated_source("pointing"))
    with pytest.raises(ValueError, match="standing"):
        sp.load_sprite_set(tmp_path / "set")


def test_pose_switch_keeps_feet_and_lower_body_in_place(sprite_set):
    renderer = sp.MultiPoseRenderer(sp.load_sprite_set(sprite_set), height_px=30)
    shape = (54, 96)
    feet, centres = set(), []
    for name in ("standing", "pointing", "writing", "unknown"):
        alpha, prem, info = renderer(Pose(x=40.0, feet_y=50.0, height=30, facing=1, sprite_pose=name), shape)
        mask = alpha > 0
        rows = np.flatnonzero(mask.any(axis=1))
        feet.add(int(rows[-1]))
        band = alpha[rows[-1] - 14:rows[-1] + 1]
        centres.append((band.sum(0) * np.arange(96)).sum() / band.sum())
        assert info["sprite_pose"] == (name if name != "unknown" else "standing")
        assert not prem[~mask].any()
    assert len(feet) == 1
    assert max(centres) - min(centres) <= 1.0


def test_pointing_mirrors_with_the_walking_direction(sprite_set):
    renderer = sp.MultiPoseRenderer(sp.load_sprite_set(sprite_set), height_px=30)
    right = renderer(Pose(x=48.0, feet_y=50.0, height=30, facing=1, sprite_pose="pointing"), (54, 96))[0]
    left = renderer(Pose(x=48.0, feet_y=50.0, height=30, facing=-1, sprite_pose="pointing"), (54, 96))[0]
    assert renderer.mirrored_for(Pose(x=0, feet_y=0, height=1, facing=-1, sprite_pose="pointing"))
    assert not renderer.mirrored_for(Pose(x=0, feet_y=0, height=1, facing=-1, sprite_pose="standing"))  # frontal
    assert (np.flatnonzero(right.any(0))[-1] - 48) > (48 - np.flatnonzero(right.any(0))[0])
    assert (48 - np.flatnonzero(left.any(0))[0]) > (np.flatnonzero(left.any(0))[-1] - 48)


def sprite_config(sprite_set, **overrides):
    options = dict(width=96, height=54, fps=10.0, frame_count=300, sprite=str(sprite_set), noise_sigma=0.0)
    options.update(overrides)
    return v2.SyntheticConfigV2(**options)


def test_phases_select_poses_and_masks_stay_exact(sprite_set):
    plan = v2.build_plan_v2("moving_long", sprite_config(sprite_set), board())
    assert plan.instructor["type"] == "sprite_set" and plan.instructor["phase_to_pose"] == v2.PHASE_POSES
    poses = {(s.phase, s.pose.sprite_pose) for s in plan.specs}
    assert ("pointing", "pointing") in poses and ("moving", "standing") in poses and ("pause", "standing") in poses
    assert all(pose == "standing" for phase, pose in poses if phase != "pointing")
    for spec, item in list(zip(plan.specs, sl.iter_synthetic_frames(plan)))[::7]:
        alpha = v2.instructor_alpha(plan, spec.pose)
        assert np.array_equal(item.mask, alpha > 0)
        assert np.array_equal(item.frame[~item.mask], plan.board.base[~item.mask])


def test_stationary_long_with_a_sprite_set_stays_still_in_the_standing_pose(sprite_set):
    plan = v2.build_plan_v2("stationary_long", sprite_config(sprite_set), board())
    start, length = v2.longest_static_run(plan.specs)
    assert length / 10.0 >= 15.0
    assert {plan.specs[k].pose.sprite_pose for k in range(start, start + length)} == {"standing"}
    assert not any(s.phase == "writing" for s in plan.specs)  # no writing events on photo boards (P0/P1)


def test_sprite_set_sequences_are_deterministic_and_verify(sprite_set, tmp_path):
    config = sprite_config(sprite_set, frame_count=40, noise_sigma=0.003)
    meta = v2.save_sequence_v2("moving_long", config, tmp_path / "a", board=board())
    v2.save_sequence_v2("moving_long", config, tmp_path / "b", board=board())
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert all((tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes() for n in names)
    assert set(meta["instructor"]["poses"]) == {"standing", "pointing", "writing"}
    assert all(p["source"]["model_generated"] for p in meta["instructor"]["poses"].values())
    assert v2.verify_saved_sequence(tmp_path / "a", board=board())["all_passed"]


# --- Prepared lecturer sprites (local data) ------------------------------------------------------

@pytest.mark.skipif(not HAVE_LECTURER, reason="prepared lecturer sprites are not in data/ (kept outside git)")
@pytest.mark.parametrize("pose", pl.POSES)
def test_prepared_lecturer_sprites(pose):
    sprite = sp.load_sprite(LECTURER_SET / pose)
    source = sprite.source
    assert source.pose == pose and source.model_generated and not source.photographic
    assert source.alpha_provenance == "generator_supplied" and not source.alpha_reviewed
    assert source.source_type == "AI-generated photorealistic image" and not source.redistributable
    assert "not a photograph of a real person" in source.notes
    assert sprite.rgb.shape[:2] == sprite.alpha.shape == (1448, 1086)
    assert not sprite.rgb[~sprite.mask].any()
    quality = sp.sprite_quality(sprite)
    sp.check_quality(quality)
    assert quality["components"] == 1
    original, _ = pl.read_png_rgba(sp.REPO_ROOT / "data/synthetic_assets/lecturer_source" / f"{pose}.png")
    expected, _ = pl.clean_alpha(original[..., 3])
    assert np.array_equal(sprite.alpha, expected)  # the stored alpha is exactly the documented clean-up
    assert np.array_equal(sprite.rgb[sprite.mask], original[..., :3][sprite.mask].astype(np.float32) / np.float32(255.0))


@pytest.mark.skipif(not HAVE_LECTURER, reason="prepared lecturer sprites are not in data/ (kept outside git)")
def test_lecturer_copies_match_their_recorded_hashes():
    report = json.loads((sp.REPO_ROOT / "outputs/stage3/synthetic_v2/lecturer_sprites_qa/preparation_report.json")
                        .read_text()) if (sp.REPO_ROOT / "outputs/stage3/synthetic_v2/lecturer_sprites_qa/"
                                          "preparation_report.json").is_file() else None
    if report is None:
        pytest.skip("preparation report not present")
    for name, entry in report["sources"].items():
        assert pl.sha256(sp.REPO_ROOT / entry["copy"]) == entry["sha256"]
