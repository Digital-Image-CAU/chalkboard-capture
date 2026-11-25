"""Instructor sprites: provenance, RGB/alpha alignment, resizing, compositing and determinism.

All sprites here are controlled synthetic fixtures written to temporary folders; no photographic
asset is needed (none is bundled with the project).
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "jiwon"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import synthetic_lecture as sl  # noqa: E402
import synthetic_lecture_v2 as v2  # noqa: E402
import synthetic_sprites as sp  # noqa: E402
from synthetic_board import quantize  # noqa: E402
from synthetic_instructor import Pose  # noqa: E402

from chalkboard_capture import io  # noqa: E402
from chalkboard_capture.video.mask import OfflineInstructorMasker  # noqa: E402


def source(**overrides):
    fields = dict(name="fixture", title="Test fixture", author="tests", license="Project-generated", url="local://tests",
                  redistributable=True, alpha_provenance="synthetic_fixture", photographic=False, facing=1)
    fields.update(overrides)
    return sp.SpriteSource(**fields)


def block_sprite():
    """48x24 canvas, 2-pixel block aligned: a body, a right arm (asymmetric) and a soft 2-px rim."""
    alpha = np.zeros((48, 24), np.float32)
    alpha[4:44, 6:16] = 1.0  # body
    alpha[10:14, 16:20] = 1.0  # right arm
    alpha[2:4, 6:16] = 128 / 255  # soft rim on top, block aligned
    rng = np.random.default_rng(7)
    rgb = quantize(0.2 + 0.6 * rng.random((48, 24, 3), dtype=np.float32))
    return rgb, alpha


@pytest.fixture
def sprite_dir(tmp_path):
    rgb, alpha = block_sprite()
    return sp.save_sprite(tmp_path / "sprite", rgb, alpha, source())


def make_board(width=96, height=54):
    rng = np.random.default_rng(3)
    return v2.PhotoBoard(quantize(0.3 + 0.1 * rng.random((height, width, 3), dtype=np.float32)), {"name": "test"})


# --- Files and provenance ------------------------------------------------------------------

def test_save_load_round_trip_keeps_rgb_and_alpha_aligned(sprite_dir):
    rgb, alpha = block_sprite()
    sprite = sp.load_sprite(sprite_dir)
    assert sprite.rgb.shape == (48, 24, 3) and sprite.alpha.shape == (48, 24)
    assert sprite.rgb.dtype == np.float32 and sprite.alpha.dtype == np.float32
    assert np.array_equal(sprite.alpha, quantize(alpha))
    assert np.array_equal(sprite.mask, alpha > 0)
    assert np.array_equal(sprite.rgb[sprite.mask], rgb[alpha > 0])
    assert not sprite.rgb[~sprite.mask].any()  # transparent pixels carry no colour
    assert set(sprite.sha256) == {"rgb.png", "alpha.png"} and sprite.source == source()


def test_missing_or_invalid_provenance_is_rejected(sprite_dir):
    data = json.loads((sprite_dir / "SOURCE.json").read_text())
    for key, value, error in (("alpha_provenance", "model_prediction", "reviewed"), ("license", " ", "license"),
                              ("alpha_provenance", "guess", "alpha_provenance"), ("photographic", True, "fixture")):
        (sprite_dir / "SOURCE.json").write_text(json.dumps({**data, key: value}))
        with pytest.raises(ValueError, match=error):
            sp.load_sprite(sprite_dir)
    reviewed = {**data, "alpha_provenance": "model_prediction", "alpha_reviewed": True, "photographic": True}
    (sprite_dir / "SOURCE.json").write_text(json.dumps(reviewed))
    assert sp.load_sprite(sprite_dir).source.alpha_reviewed
    (sprite_dir / "SOURCE.json").write_text(json.dumps({k: v for k, v in data.items() if k != "license"}))
    with pytest.raises(ValueError, match="missing"):
        sp.load_sprite(sprite_dir)
    (sprite_dir / "SOURCE.json").unlink()
    with pytest.raises(FileNotFoundError):
        sp.load_sprite(sprite_dir)


def test_misaligned_or_coloured_alpha_files_are_rejected(sprite_dir):
    io.write_image(sprite_dir / "alpha.png", np.ones((48, 23), np.float32))
    with pytest.raises(ValueError, match="aligned"):
        sp.load_sprite(sprite_dir)
    io.write_image(sprite_dir / "alpha.png", np.dstack([np.ones((48, 24)), np.zeros((48, 24)), np.ones((48, 24))]).astype(np.float32))
    with pytest.raises(ValueError, match="grey"):
        sp.load_sprite(sprite_dir)


def test_quality_report_and_rejection_of_fragments_and_cut_offs():
    rgb, alpha = block_sprite()
    clean = sp.Sprite(rgb, alpha, source())
    quality = sp.sprite_quality(clean)
    assert quality["components"] == 1 and quality["largest_component_fraction"] == 1.0
    assert quality["bbox"] == [6, 2, 20, 44] and not quality["touches_image_border"]
    sp.check_quality(quality)
    speck = alpha.copy()
    speck[46, 1] = 1.0
    speck[30:34, 20:23] = 1.0  # detached 12-pixel fragment
    with pytest.raises(ValueError, match="fragments"):
        sp.check_quality(sp.sprite_quality(sp.Sprite(rgb, speck, source())))
    cut = alpha.copy()
    cut[44:48, 6:16] = 1.0
    with pytest.raises(ValueError, match="border"):
        sp.check_quality(sp.sprite_quality(sp.Sprite(rgb, cut, source())))


def test_procedural_fixture_is_clean_and_labelled_non_photographic(tmp_path):
    rgb, alpha, src = sp.make_procedural_fixture(120)
    assert not src.photographic and src.alpha_provenance == "synthetic_fixture"
    sprite = sp.load_sprite(sp.save_sprite(tmp_path / "f", rgb, alpha, src))
    sp.check_quality(sp.sprite_quality(sprite))


# --- Resizing -------------------------------------------------------------------------------

def test_block_aligned_downscale_preserves_alpha_and_mask_exactly():
    rgb, alpha = block_sprite()
    sprite = sp.Sprite(rgb, alpha, source())
    prepared = sp.prepare_sprite(sprite, height_px=21)  # silhouette rows 2..44 (42 rows) -> 21 rows
    crop_a, crop_rgb = alpha[2:44, 6:20], rgb[2:44, 6:20]
    blocks = crop_a.reshape(21, 2, 7, 2).mean(axis=(1, 3))
    assert prepared.alpha.shape == (21, 7) and prepared.height_px == 21 and prepared.foot_row == 21
    assert np.array_equal(prepared.alpha, quantize(blocks))
    assert np.array_equal(prepared.alpha > 0, crop_a.reshape(21, 2, 7, 2).any(axis=(1, 3)))
    expected = (crop_rgb * crop_a[..., None]).reshape(21, 2, 7, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(prepared.premultiplied, np.minimum(expected, prepared.alpha[..., None]), atol=1e-6)


@pytest.mark.parametrize("height_px", [9, 17, 30, 61])
def test_resized_sprite_invariants(height_px):
    rgb, alpha = block_sprite()
    prepared = sp.prepare_sprite(sp.Sprite(rgb, alpha, source()), height_px)
    assert prepared.height_px == height_px and prepared.alpha.shape[0] == height_px
    assert np.array_equal(prepared.alpha, quantize(prepared.alpha))
    assert (prepared.premultiplied <= prepared.alpha[..., None] + 1e-7).all()
    assert not prepared.premultiplied[prepared.alpha == 0].any()
    mirrored = sp.prepare_sprite(sp.Sprite(rgb, alpha, source()), height_px, mirror=True)
    assert np.array_equal(mirrored.alpha, prepared.alpha[:, ::-1])
    assert np.array_equal(mirrored.premultiplied, prepared.premultiplied[:, ::-1])
    assert mirrored.anchor_x == pytest.approx(prepared.alpha.shape[1] - 1 - prepared.anchor_x)


# --- Placement and compositing --------------------------------------------------------------

def test_renderer_places_the_prepared_sprite_at_integer_offsets_and_clips_at_borders():
    rgb, alpha = block_sprite()
    renderer = sp.SpriteRenderer(sp.Sprite(rgb, alpha, source()), 21)
    for x, feet in ((40.3, 30.0), (2.0, 25.6), (94.0, 60.0), (-50.0, 30.0)):
        pose = Pose(x=x, feet_y=feet, height=21, facing=1)
        a, prem, info = renderer(pose, (54, 96))
        prepared, x0, y0 = renderer.placement(pose)
        canvas = np.zeros((54 + 200, 96 + 200), np.float32)
        canvas[100 + y0:100 + y0 + prepared.alpha.shape[0], 100 + x0:100 + x0 + prepared.alpha.shape[1]] = prepared.alpha
        assert np.array_equal(a, canvas[100:154, 100:196])
        assert not prem[a == 0].any() and info["offset"] == (x0, y0)


@pytest.mark.parametrize("flip,facing,expected", [("auto", 1, False), ("auto", -1, True), ("auto", 0, False),
                                                  ("none", -1, False), ("always", 1, True)])
def test_flip_policy(flip, facing, expected):
    rgb, alpha = block_sprite()
    renderer = sp.SpriteRenderer(sp.Sprite(rgb, alpha, source(facing=1)), 21, flip)
    assert renderer.mirrored_for(Pose(x=0, feet_y=0, height=21, facing=facing)) is expected


def sprite_config(sprite_dir, **overrides):
    options = dict(width=96, height=54, fps=10.0, frame_count=120, sprite=str(sprite_dir), noise_sigma=0.0)
    options.update(overrides)
    return v2.SyntheticConfigV2(**options)


@pytest.mark.parametrize("scenario", v2.SCENARIOS)
def test_composited_frames_have_exact_masks_and_untouched_board(sprite_dir, scenario):
    plan = v2.build_plan_v2(scenario, sprite_config(sprite_dir), make_board())
    assert plan.instructor["type"] == "sprite" and plan.instructor["source"]["photographic"] is False
    for spec, item in list(zip(plan.specs, sl.iter_synthetic_frames(plan)))[::4]:
        alpha = v2.instructor_alpha(plan, spec.pose)
        assert np.array_equal(item.mask, alpha > 0)
        outside = ~item.mask
        assert np.array_equal(item.frame[outside], plan.board.base[outside])
        if spec.pose is not None:
            prepared, _, _ = plan.renderer.placement(spec.pose)
            _, prem, _ = plan.renderer(spec.pose, (54, 96))
            opaque = alpha == 1.0
            assert np.array_equal(item.frame[opaque], quantize(prem)[opaque])  # sprite colour, no board leak
            assert item.mask.sum() <= (prepared.alpha > 0).sum()


def test_sprite_scale_follows_the_board_estimate(sprite_dir):
    config = sprite_config(sprite_dir, background="chalk_black_sparse")
    height_px, feet_y = v2.sprite_geometry(config, 1.75)
    assert height_px == round(1.75 / 1.4 * 54) and feet_y == pytest.approx(54 * (1 + 1.0 / 1.4))
    bigger = v2.sprite_geometry(sprite_config(sprite_dir, sprite_scale=1.2), 1.75)[0]
    assert bigger == round(1.2 * 1.75 / 1.4 * 54)
    assert set(v2.BOARD_SCALE) == set(v2.ASSETS)


def test_stationary_long_sprite_is_still_and_moving_long_moves_horizontally(sprite_dir):
    config = sprite_config(sprite_dir, frame_count=300)
    plan = v2.build_plan_v2("stationary_long", config, make_board())
    start, length = v2.longest_static_run(plan.specs)
    assert length / 10.0 >= 15.0
    masks = [item.mask for k, item in enumerate(sl.iter_synthetic_frames(plan)) if start <= k < start + length]
    assert all(np.array_equal(masks[0], m) for m in masks)

    plan = v2.build_plan_v2("moving_long", config, make_board())
    tops = {int(np.flatnonzero(item.mask.any(axis=1))[0]) for item in sl.iter_synthetic_frames(plan) if item.mask.any()}
    assert len(tops) == 1  # constant vertical placement: horizontal movement only
    facings = {s.pose.facing for s in plan.specs}
    assert facings == {-1, 1}
    for spec in plan.specs[::10]:
        assert plan.renderer.mirrored_for(spec.pose) == (spec.pose.facing == -1)


def test_sprite_generation_is_deterministic_and_verifiable(sprite_dir, tmp_path):
    config = sprite_config(sprite_dir, frame_count=30, noise_sigma=0.003)
    board = make_board()
    a = v2.save_sequence_v2("moving_long", config, tmp_path / "a", board=board)
    v2.save_sequence_v2("moving_long", config, tmp_path / "b", board=board)
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert all((tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes() for n in names)
    assert a["generator"].endswith("(P1 sprite)") and a["instructor"]["sha256"] == sp.load_sprite(sprite_dir).sha256
    assert a["config"]["sprite"] == str(sprite_dir)
    report = v2.verify_saved_sequence(tmp_path / "a", board=board)
    assert report["all_passed"] and report["frames"] == 30


def test_offline_masker_runs_on_sprite_frames(sprite_dir, tmp_path):
    v2.save_sequence_v2("stationary_long", sprite_config(sprite_dir, frame_count=20), tmp_path / "s", board=make_board())
    seq = sl.load_sequence(tmp_path / "s")
    masker = OfflineInstructorMasker(seq.frame_reader, fps=seq.fps, frame_count=seq.frame_count, step=5,
                                     processing_size=(seq.width, seq.height))
    for index, frame in seq.iter_frames(step=5):
        assert masker.mask_frame(index, frame).shape == seq.mask(index).shape


def test_procedural_config_metadata_is_unchanged_by_the_sprite_fields(sprite_dir):
    procedural = v2.SyntheticConfigV2()
    assert not set(v2.SPRITE_FIELDS) & set(procedural.metadata_dict())
    assert v2.SyntheticConfigV2(**procedural.metadata_dict()) == procedural
    with_sprite = sprite_config(sprite_dir)
    assert v2.SyntheticConfigV2(**with_sprite.metadata_dict()) == with_sprite
    assert v2.build_plan_v2("moving_long", v2.SyntheticConfigV2(width=96, height=54, frame_count=5),
                            make_board()).renderer is None
    for bad in (dict(sprite_flip="sideways"), dict(sprite_scale=3.0)):
        with pytest.raises(ValueError):
            sprite_config(sprite_dir, **bad)


def test_sprite_module_does_not_import_cv2():
    text = (EXPERIMENT_DIR / "synthetic_sprites.py").read_text()
    assert "import cv2" not in text and "from cv2" not in text
    assert dataclasses.is_dataclass(sp.SpriteSource)
