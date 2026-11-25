"""Synthetic Lecture V2 (P0): photo boards, long timelines, exact masks, compatibility.

Core tests inject a textured test board, so they need no data files. Tests that use the real board
photographs are skipped when the team data is not present.
"""

import csv
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "jiwon"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import evaluate_synthetic_masks as ev  # noqa: E402
import synthetic_assets as sa  # noqa: E402
import synthetic_lecture as sl  # noqa: E402
import synthetic_lecture_v2 as v2  # noqa: E402
from synthetic_board import quantize  # noqa: E402
from synthetic_instructor import render_instructor  # noqa: E402

from chalkboard_capture.video.mask import OfflineInstructorMasker  # noqa: E402


def make_board(width, height, seed=0):
    rng = np.random.default_rng(seed)
    image = quantize(0.25 + 0.1 * rng.random((height, width, 3), dtype=np.float32))
    return v2.PhotoBoard(image, {"name": "test_texture", "license": "generated in the test"})


def make_config(**overrides):
    options = dict(width=96, height=54, fps=10.0, frame_count=300, seed=0)
    options.update(overrides)
    return v2.SyntheticConfigV2(**options)


@functools.lru_cache(maxsize=None)
def rendered(scenario, **overrides):
    config = make_config(**overrides)
    plan = v2.build_plan_v2(scenario, config, make_board(config.width, config.height))
    return plan, tuple(sl.iter_synthetic_frames(plan))


def _rendered(scenario, **overrides):
    return rendered(scenario, **dict(sorted(overrides.items())))


# --- Assets --------------------------------------------------------------------------------

def test_area_resize_preserves_constants_and_block_means():
    rng = np.random.default_rng(1)
    image = rng.random((8, 12, 3)).astype(np.float32)
    half = sa.area_resize(image, 4, 6)
    assert half.dtype == np.float32 and half.shape == (4, 6, 3)
    expected = image.reshape(4, 2, 6, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(half, expected, atol=1e-6)
    constant = np.full((37, 53, 3), 0.4, np.float32)
    np.testing.assert_allclose(sa.area_resize(constant, 10, 17), 0.4, atol=1e-6)
    np.testing.assert_allclose(sa.area_resize(image, 5, 7).mean(), image.mean(), atol=1e-6)


@pytest.mark.parametrize("box,aspect", [((0, 0, 400, 100), 16 / 9), ((10, 20, 110, 420), 16 / 9), ((0, 0, 160, 90), 16 / 9)])
def test_fit_crop_has_requested_aspect_and_stays_inside(box, aspect):
    x0, y0, x1, y1 = sa.fit_crop(box, aspect)
    assert box[0] <= x0 < x1 <= box[2] and box[1] <= y0 < y1 <= box[3]
    assert abs((x1 - x0) / (y1 - y0) - aspect) < 0.02


def _asset(tmp_path, sources_name, sources_text, license_text="CC BY 4.0", page="https://example.org/a"):
    image = tmp_path / "board.jpg"
    image.write_bytes(b"not really a jpeg")
    sources = tmp_path / sources_name
    sources.write_text(sources_text)
    return sa.BoardAsset("t", str(image), (0, 0, 16, 9), "chalkboard", license_text, str(sources), page, True, "")


def test_verify_asset_checks_the_saved_license_entry(tmp_path):
    header = "file,downloaded_as,original_width,original_height,license,commons_title,source_page\n"
    good = _asset(tmp_path, "SOURCES.csv", header + "board.jpg,original,16,9,CC BY 4.0,File:A.jpg,https://example.org/a\n")
    provenance = sa.verify_asset(good)
    assert provenance["source_title"] == "File:A.jpg" and len(provenance["sha256"]) == 64
    with pytest.raises(ValueError, match="license mismatch"):
        sa.verify_asset(_asset(tmp_path, "SOURCES.csv", header + "board.jpg,original,16,9,CC0,File:A.jpg,https://example.org/a\n"))
    with pytest.raises(ValueError, match="not listed"):
        sa.verify_asset(_asset(tmp_path, "SOURCES.csv", header + "other.jpg,original,16,9,CC BY 4.0,File:A.jpg,https://example.org/a\n"))
    with pytest.raises(ValueError, match="usage restriction"):
        sa.verify_asset(_asset(tmp_path, "SOURCES.txt", "Source: https://example.org/a\nFree for all.\n"))
    restricted = _asset(tmp_path, "SOURCES.txt", "Source: https://example.org/a\nNo license stated; team-internal only.\n")
    assert sa.verify_asset(restricted)["source_title"].startswith("Source")


def _assets_available():
    return all(a.file.is_file() and (sa.REPO_ROOT / a.sources_file).is_file() for a in sa.ASSETS.values())


@pytest.mark.skipif(not _assets_available(), reason="board photographs are not in data/ (team Drive)")
@pytest.mark.parametrize("name", sorted(sa.ASSETS))
def test_real_assets_are_verified_and_loaded_on_the_8_bit_grid(name):
    board, provenance = sa.load_board(name, 64, 36)
    assert board.shape == (36, 64, 3) and board.dtype == np.float32
    assert 0.0 <= board.min() and board.max() <= 1.0 and np.array_equal(board, quantize(board))
    assert provenance["license"] == sa.ASSETS[name].license
    assert provenance["redistributable"] == (name != "whiteboard_accessmath")
    assert not np.allclose(board, board.mean(axis=(0, 1)))  # a real texture, not a flat colour


def test_photo_board_has_one_fixed_state():
    board = make_board(32, 18)
    assert np.array_equal(board.render(frozenset()), board.base)
    with pytest.raises(ValueError):
        board.render({1})
    with pytest.raises(ValueError):
        v2.PhotoBoard(board.base + np.float32(0.001), {})  # off the 8-bit grid


# --- Frames and ground truth ---------------------------------------------------------------

@pytest.mark.parametrize("scenario", v2.SCENARIOS)
def test_shapes_dtypes_ranges_and_alignment(scenario):
    plan, items = _rendered(scenario)
    assert len(items) == 300 and [i.index for i in items] == list(range(300))
    for spec, item in zip(plan.specs[::7], items[::7]):
        assert item.frame.shape == (54, 96, 3) and item.frame.dtype == np.float32
        assert item.mask.shape == (54, 96) and item.mask.dtype == np.bool_
        assert 0.0 <= item.frame.min() and item.frame.max() <= 1.0
        assert np.array_equal(item.board, plan.board.base)
        alpha = (np.zeros((54, 96), np.float32) if spec.pose is None else
                 render_instructor(spec.pose, (54, 96), sl.make_palette(plan.board.base.mean(axis=(0, 1)), None), 1.0)[0])
        assert np.array_equal(item.mask, alpha > 0)


@pytest.mark.parametrize("scenario", v2.SCENARIOS)
@pytest.mark.parametrize("edge_width", [0.0, 1.0])
def test_pixels_outside_mask_are_exactly_the_clean_board(scenario, edge_width):
    plan, items = _rendered(scenario, noise_sigma=0.0, edge_width=edge_width)
    for item in items[::3]:
        outside = ~item.mask
        assert np.array_equal(item.frame[outside], item.board[outside])
        if edge_width == 0.0 and item.mask.any():
            diff = np.abs(item.frame - item.board).max(axis=-1)[item.mask]
            assert (diff > 0.02).mean() > 0.9


def test_noise_outside_mask_is_reproducible_from_the_seed():
    _, items = _rendered("moving_long")
    for item in items[::50]:
        noise = np.random.default_rng([0, 2, item.index]).normal(0.0, 0.003, item.frame.shape).astype(np.float32)
        outside = ~item.mask
        assert np.array_equal(item.frame[outside], quantize(item.board + noise)[outside])


def _longest_identical_run(masks):
    best = run = 1
    for a, b in zip(masks, masks[1:]):
        run = run + 1 if a.any() and np.array_equal(a, b) else 1
        best = max(best, run)
    return best


def test_stationary_long_has_a_long_perfectly_still_interval():
    plan, items = _rendered("stationary_long")
    run = _longest_identical_run([i.mask for i in items])
    assert run / 10.0 >= 15.0  # 30 s clip at 10 fps: at least 15 s of identical masks
    start, length = v2.longest_static_run(plan.specs)
    assert length == run and all(items[k].metadata["phase"] in ("raise_hand", "stationary")
                                 for k in range(start, start + length))
    assert not items[0].mask.any() or items[0].mask.mean() < 0.02  # enters from outside the frame
    assert not items[-1].mask.any() and items[-1].metadata["phase"] == "absent"
    phases = [p["phase"] for p in v2.phase_table(plan.specs, 10.0)]
    assert phases == [p for p, _ in v2.STATIONARY_PHASES]


def test_stationary_interval_scales_with_duration():
    plan, _ = _rendered("stationary_long", frame_count=200)  # 20 s at 10 fps
    assert v2.longest_static_run(plan.specs)[1] / 10.0 >= 10.0


def test_moving_long_moves_smoothly_without_long_stops():
    plan, items = _rendered("moving_long")
    assert all(i.mask.any() for i in items)
    assert _longest_identical_run([i.mask for i in items]) / 10.0 <= v2.MOVING_PAUSE_SECONDS[1] + 0.11
    xs = np.array([s.pose.x for s in plan.specs])
    assert xs.max() - xs.min() > 0.4 * 96
    speed = np.abs(np.diff(xs)) * 10.0 / 96
    assert speed.max() <= 1.875 * v2.MOVING_SPEED[1] + 0.01  # min-jerk peak speed bound, no jumps
    assert {"moving", "pause", "pointing"} >= {s.phase for s in plan.specs}


@pytest.mark.parametrize("scenario", v2.SCENARIOS)
def test_same_seed_is_identical_and_other_seed_differs(scenario):
    config = make_config(frame_count=60)
    a = v2.build_plan_v2(scenario, config, make_board(96, 54))
    b = v2.build_plan_v2(scenario, config, make_board(96, 54))
    c = v2.build_plan_v2(scenario, make_config(frame_count=60, seed=1), make_board(96, 54))
    assert a.specs == b.specs and a.specs != c.specs
    for x, y in zip(sl.iter_synthetic_frames(a), sl.iter_synthetic_frames(b)):
        assert np.array_equal(x.frame, y.frame) and np.array_equal(x.mask, y.mask)


def test_v2_timeline_seeds_do_not_reuse_v1_streams():
    plan_v1 = sl.build_plan("moving", sl.SyntheticConfig(width=96, height=54, frame_count=30))
    plan_v2, _ = _rendered("moving_long")
    assert [s.pose for s in plan_v1.specs] != [s.pose for s in plan_v2.specs[:30]]


@pytest.mark.parametrize("kwargs", [dict(background="nope"), dict(width=8), dict(frame_count=0), dict(fps=0),
                                    dict(noise_sigma=1.0)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        make_config(**kwargs)


def test_board_shape_must_match_config():
    with pytest.raises(ValueError):
        v2.build_plan_v2("moving_long", make_config(), make_board(64, 36))
    with pytest.raises(ValueError):
        v2.build_plan_v2("moving", make_config(), make_board(96, 54))


# --- Saving, loading, verification and compatibility ---------------------------------------

@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2")
    config = make_config(frame_count=40)
    board = make_board(96, 54)
    for scenario in v2.SCENARIOS:
        v2.save_sequence_v2(scenario, config, root / scenario, board=board)
    return root, board


def test_save_load_round_trip_and_bit_exact_verification(saved):
    root, board = saved
    seq = sl.load_sequence(root / "stationary_long")
    meta = seq.metadata
    assert meta["schema_version"] == 2 and meta["scenario"] == "stationary_long"
    assert meta["config"]["background"] == v2.DEFAULT_ASSET and meta["background"]["name"] == "test_texture"
    assert [p["phase"] for p in meta["timeline"]][0] == "enter"
    assert (seq.frame_count, seq.width, seq.height, seq.fps) == (40, 96, 54, 10.0)
    assert len(meta["board_states"]) == 1 and meta["board_segments"][0]["last_frame"] == 39
    assert np.array_equal(seq.board(17), board.base)
    index, frame = seq.frame_reader(5)
    assert index == 5 and frame.dtype == np.float32 and seq.mask(5).dtype == np.bool_
    with open(root / "stationary_long" / "frames.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 40

    report = v2.verify_saved_sequence(root / "stationary_long", board=board)
    assert report["all_passed"] and report["frames"] == 40 and report["max_abs_outside_residual"] == 0.0
    assert json.loads((root / "stationary_long" / "validation.json").read_text())["all_passed"]


def test_verification_detects_a_corrupted_mask(saved, tmp_path):
    root, board = saved
    import shutil

    copy = tmp_path / "moving_long"
    shutil.copytree(root / "moving_long", copy)
    from chalkboard_capture import io

    mask = sl.load_sequence(copy).mask(10)
    mask[0, 0] = ~mask[0, 0]
    io.write_image(copy / "masks" / "mask_0010.png", mask.astype(np.float32))
    report = v2.verify_saved_sequence(copy, board=board)
    assert not report["all_passed"] and report["masks_equal_alpha"] == 39


def test_offline_instructor_masker_runs_on_v2_frames(saved):
    root, _ = saved
    seq = sl.load_sequence(root / "moving_long")
    masker = OfflineInstructorMasker(seq.frame_reader, fps=seq.fps, frame_count=seq.frame_count, step=5,
                                     processing_size=(seq.width, seq.height))
    for index, frame in seq.iter_frames(step=5, stop=15):
        pred = masker.mask_frame(index, frame)
        assert pred.shape == seq.mask(index).shape and pred.dtype == np.bool_


def test_evaluator_accepts_v2_scenarios_and_rejects_unknown_ones(saved, tmp_path):
    root, _ = saved
    out = tmp_path / "eval"
    ev.main(["--data", str(root), "--output", str(out), "--scenarios", "moving_long", "stationary_long",
             "--steps", "5", "--worst", "2"])
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["grids"]["step5"]["P1"]["scenarios"]) == {"moving_long", "stationary_long"}
    assert summary["grids"]["step5"]["P1"]["overall"]["n_frames"] == 2 * 8
    with pytest.raises(SystemExit):
        ev.main(["--data", str(root), "--output", str(tmp_path / "other"), "--scenarios", "does_not_exist"])


def test_saving_twice_gives_identical_files_regardless_of_number_types(tmp_path):
    board = make_board(96, 54)
    v2.save_sequence_v2("moving_long", make_config(frame_count=12, fps=10), tmp_path / "a", board=board)
    v2.save_sequence_v2("moving_long", make_config(frame_count=12, fps=10.0), tmp_path / "b", board=board)
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert names and all((tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes() for n in names)


def test_packed_masks_round_trip():
    rng = np.random.default_rng(0)
    masks = [rng.random((7, 13)) > 0.5 for _ in range(4)]
    packed = ev.PackedMasks(masks, (7, 13))
    assert len(packed) == 4 and all(np.array_equal(packed[i], m) and packed[i].dtype == np.bool_
                                    for i, m in enumerate(masks))


def test_v1_metadata_has_no_v2_fields(tmp_path):
    meta = sl.save_sequence("moving", sl.SyntheticConfig(width=64, height=36, frame_count=3), tmp_path / "v1")
    assert meta["schema_version"] == 1
    assert not {"generator", "background", "timeline", "longest_still_interval"} & set(meta)
    assert list(meta)[-1] == "frames"


def test_v2_files_do_not_import_cv2():
    for name in ("synthetic_assets.py", "synthetic_lecture_v2.py", "generate_synthetic_lecture_v2.py"):
        text = (EXPERIMENT_DIR / name).read_text()
        assert "import cv2" not in text and "from cv2" not in text
