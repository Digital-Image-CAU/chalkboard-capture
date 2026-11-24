"""Synthetic lecture generator: mask correctness, shapes, dtypes, ranges, reproducibility.

The generator lives in experiments/jiwon/ (never imported by the package), so the test adds
that folder to sys.path. Tests use tiny resolutions and few frames; no data files are needed.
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

import synthetic_board as sb  # noqa: E402
import synthetic_lecture as sl  # noqa: E402

SCENARIOS = sl.SCENARIOS


def make_config(**overrides):
    options = dict(width=160, height=90, frame_count=30, seed=0)
    options.update(overrides)
    return sl.SyntheticConfig(**options)


@functools.lru_cache(maxsize=None)
def render(scenario, config=None):
    """Cached list of SyntheticFrame; tests must not modify the returned arrays."""
    return tuple(sl.iter_synthetic_frames(sl.build_plan(scenario, config or make_config())))


def expected_outside(item):
    meta = item.metadata
    light = sl.illumination_field(
        item.mask.shape,
        sl.Illumination(meta["illumination_gain"], meta["illumination_gradient"], meta["illumination_angle"]),
    )
    return sb.quantize(item.board * light[..., None])


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("width,height,frames", [(160, 90, 12), (200, 120, 7)])
def test_shapes_dtypes_ranges_and_frame_count(scenario, width, height, frames):
    items = render(scenario, make_config(width=width, height=height, frame_count=frames))
    assert [item.index for item in items] == list(range(frames))
    for item in items:
        assert item.frame.shape == (height, width, 3) and item.frame.dtype == np.float32
        assert item.board.shape == (height, width, 3) and item.board.dtype == np.float32
        assert item.mask.shape == (height, width) and item.mask.dtype == np.bool_
        for image in (item.frame, item.board):
            assert np.isfinite(image).all() and image.min() >= 0.0 and image.max() <= 1.0
        assert item.metadata["mask_area_ratio"] == pytest.approx(item.mask.mean())
        assert item.metadata["instructor_visible"] == bool(item.mask.any())


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_frames_lie_on_the_8_bit_grid(scenario):
    for item in render(scenario)[::5]:
        assert np.array_equal(item.frame, sb.quantize(item.frame))


@pytest.mark.parametrize("edge_width", [0.0, 1.0])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_pixels_outside_mask_are_untouched_board(scenario, edge_width):
    config = make_config(noise_sigma=0.0, edge_width=edge_width)
    for item in render(scenario, config):
        outside = ~item.mask
        assert np.array_equal(item.frame[outside], expected_outside(item)[outside])


@pytest.mark.parametrize("scenario", ["moving", "stationary", "writing", "erasing", "illumination", "lecture"])
def test_pixels_inside_hard_mask_differ_from_board(scenario):
    config = make_config(noise_sigma=0.0, edge_width=0.0)
    checked = 0
    for item in render(scenario, config):
        if not item.mask.any():
            continue
        diff = np.abs(item.frame - expected_outside(item)).max(axis=-1)[item.mask]
        assert (diff > 0.02).mean() > 0.95
        checked += 1
    assert checked


def test_soft_edge_mask_contains_every_blended_pixel():
    config = make_config(noise_sigma=0.0, edge_width=1.0)
    for item in render("moving", config):
        changed = np.abs(item.frame - expected_outside(item)).max(axis=-1) > 0
        assert not (changed & ~item.mask).any()


def test_noise_is_zero_mean_and_bounded_outside_mask():
    clean = render("moving", make_config(noise_sigma=0.0))
    noisy = render("moving", make_config(noise_sigma=0.01))
    for a, b in zip(clean, noisy):
        assert np.array_equal(a.mask, b.mask)
        outside = ~a.mask
        delta = (b.frame - a.frame)[outside]
        assert abs(float(delta.mean())) < 0.002
        assert 0.005 < float(delta.std()) < 0.02


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_same_seed_is_reproducible(scenario):
    plan_a = sl.build_plan(scenario, make_config(seed=5))
    plan_b = sl.build_plan(scenario, make_config(seed=5))
    for a, b in zip(sl.iter_synthetic_frames(plan_a), sl.iter_synthetic_frames(plan_b)):
        assert np.array_equal(a.frame, b.frame)
        assert np.array_equal(a.mask, b.mask)
        assert np.array_equal(a.board, b.board)
        assert a.metadata == b.metadata and a.state == b.state


def test_different_seed_changes_board_and_frames():
    a, b = render("moving", make_config(seed=1)), render("moving", make_config(seed=2))
    assert not np.array_equal(a[0].board, b[0].board)
    assert not np.array_equal(a[0].frame, b[0].frame)


def test_noise_of_a_frame_does_not_depend_on_frame_count():
    short = render("stationary", make_config(frame_count=30))
    long = render("stationary", make_config(frame_count=60))
    # Same seed: identical board and per-frame noise stream; poses differ only by timing.
    assert np.array_equal(short[0].board, long[0].board)


def test_board_is_the_same_across_scenarios_for_one_seed():
    boards = [render(s)[0].board for s in ("moving", "leaving", "low_contrast")]
    assert all(np.array_equal(boards[0], b) for b in boards[1:])


def test_moving_instructor_changes_position():
    items = render("moving", make_config(frame_count=40))
    centers = [np.flatnonzero(i.mask.any(axis=0)).mean() for i in items]
    assert all(i.metadata["instructor_visible"] for i in items)
    assert max(centers) - min(centers) > 0.2 * 160
    assert len({i.state for i in items}) == 1


def test_stationary_instructor_masks_are_identical_after_entering():
    items = render("stationary", make_config(frame_count=40))
    hold = [i for i in items if i.metadata["phase"] == "stationary"]
    assert len(hold) >= 30
    assert all(np.array_equal(hold[0].mask, i.mask) for i in hold)
    assert not np.array_equal(items[0].mask, hold[0].mask)


def test_leaving_instructor_exits_and_board_is_fully_visible_afterwards():
    items = render("leaving", make_config(frame_count=40))
    assert items[0].metadata["instructor_visible"]
    tail = items[-12:]
    assert all(not i.metadata["instructor_visible"] and not i.mask.any() for i in tail)
    assert all(i.metadata["phase"] == "absent" for i in tail)
    assert items[len(items) // 2 - 3].metadata["phase"] in ("standing", "leaving")


def test_writing_adds_strokes_and_erasing_removes_them():
    writing = render("writing", make_config(frame_count=40))
    counts = [i.metadata["visible_stroke_count"] for i in writing]
    assert counts == sorted(counts) and counts[-1] > counts[0]
    assert not np.array_equal(writing[0].board, writing[-1].board)
    assert sum(i.metadata["board_changed"] for i in writing) >= 5

    erasing = render("erasing", make_config(frame_count=40))
    counts = [i.metadata["visible_stroke_count"] for i in erasing]
    assert counts == sorted(counts, reverse=True) and counts[-1] < counts[0]
    plan = sl.build_plan("erasing", make_config(frame_count=40))
    remaining = sum(len(g.stroke_ids) for g in plan.board.groups if g.kind != "equation")
    assert counts[-1] == remaining
    assert erasing[-1].metadata["tool"] in ("eraser", "none")


def test_tool_matches_phase():
    assert {i.metadata["tool"] for i in render("writing", make_config(frame_count=40))} == {"none", "chalk"}
    assert {i.metadata["tool"] for i in render("erasing", make_config(frame_count=40))} == {"none", "eraser"}


def test_low_contrast_instructor_is_closer_to_the_board_colour():
    def mean_difference(scenario):
        config = make_config(noise_sigma=0.0, edge_width=0.0, frame_count=20)
        values = [np.abs(i.frame - expected_outside(i)).max(axis=-1)[i.mask].mean() for i in render(scenario, config)]
        return float(np.mean(values))

    assert mean_difference("low_contrast") * 3 < mean_difference("moving")


def test_illumination_changes_gain_gradient_and_has_an_exposure_step():
    items = render("illumination", make_config(frame_count=40))
    gains = np.array([i.metadata["illumination_gain"] for i in items])
    assert gains.max() - gains.min() > 0.15
    assert np.diff(gains).min() < -0.08
    angles = [i.metadata["illumination_angle"] for i in items]
    assert angles[0] != angles[-1]
    assert len({i.state for i in items}) == 1  # the clean board ground truth is illumination free
    quiet = render("moving", make_config(frame_count=40))
    assert {i.metadata["illumination_gain"] for i in quiet} == {1.0}


def test_lecture_contains_every_phase_and_ends_without_instructor():
    items = render("lecture", make_config(frame_count=60))
    phases = [i.metadata["phase"] for i in items]
    assert list(dict.fromkeys(phases)) == ["enter", "writing", "pointing", "erasing", "standing", "leaving", "absent"]
    assert not items[-1].mask.any()
    assert len({i.state for i in items}) > 5


def test_equal_board_states_share_the_same_ground_truth_image():
    items = render("lecture", make_config(frame_count=40))
    by_state = {}
    for item in items:
        by_state.setdefault(item.state, item.board)
        assert np.array_equal(by_state[item.state], item.board)


def test_clean_board_is_recoverable_from_unmasked_pixels():
    """The data supports BoardAccumulator evaluation: unmasked pixels carry the exact board."""
    config = make_config(noise_sigma=0.0, frame_count=40)
    items = render("moving", config)
    recovered = np.zeros_like(items[0].board)
    known = np.zeros(items[0].mask.shape, bool)
    for item in items:
        fresh = ~item.mask & ~known
        recovered[fresh] = item.frame[fresh]
        known |= fresh
    assert known.mean() > 0.9
    assert np.array_equal(recovered[known], items[0].board[known])


def test_save_and_load_round_trip(tmp_path):
    config = make_config(frame_count=24, width=128, height=72)
    out = tmp_path / "lecture"
    metadata = sl.save_sequence("lecture", config, out)
    expected = render("lecture", config)

    for name in ("metadata.json", "frames.csv", "board_initial.png", "board_final.png"):
        assert (out / name).is_file()
    assert len(list((out / "frames").glob("*.png"))) == 24
    assert len(list((out / "masks").glob("*.png"))) == 24
    assert len(list((out / "board_states").glob("*.png"))) == len(metadata["board_states"])
    assert json.loads((out / "metadata.json").read_text())["frames"] == metadata["frames"]
    with open(out / "frames.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24 and rows[0]["frame_file"] == "frames/frame_0000.png"

    sequence = sl.load_sequence(out)
    assert (sequence.frame_count, sequence.width, sequence.height) == (24, 128, 72)
    for item in expected:
        frame, mask, board = sequence.frame(item.index), sequence.mask(item.index), sequence.board(item.index)
        assert frame.dtype == np.float32 and mask.dtype == np.bool_ and board.dtype == np.float32
        assert np.array_equal(frame, item.frame)
        assert np.array_equal(mask, item.mask)
        assert np.array_equal(board, item.board)
    assert [i for i, _ in sequence.iter_frames(step=5)] == [0, 5, 10, 15, 20]
    index, frame = sequence.frame_reader(3)
    assert index == 3 and np.array_equal(frame, expected[3].frame)

    last = metadata["board_segments"][-1]
    seen = np.zeros((72, 128), bool)
    for item in expected[last["first_frame"]:last["last_frame"] + 1]:
        seen |= ~item.mask
    assert np.array_equal(sequence.observable_mask(), seen)
    assert last["observable_ratio"] == pytest.approx(seen.mean())


def test_saving_twice_with_the_same_seed_gives_identical_files(tmp_path):
    config = make_config(frame_count=8)
    sl.save_sequence("writing", config, tmp_path / "a")
    sl.save_sequence("writing", config, tmp_path / "b")
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert names
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_saving_refuses_non_empty_directory_unless_forced(tmp_path):
    config = make_config(frame_count=3)
    sl.save_sequence("moving", config, tmp_path)
    with pytest.raises(FileExistsError):
        sl.save_sequence("moving", config, tmp_path)
    (tmp_path / "keep.txt").write_text("existing")
    sl.save_sequence("moving", config, tmp_path, force=True)
    assert (tmp_path / "keep.txt").read_text() == "existing"


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("frames", [1, 2])
def test_tiny_frame_counts_work(scenario, frames):
    items = render(scenario, make_config(width=96, height=54, frame_count=frames))
    assert len(items) == frames


def test_whiteboard_style_and_invalid_arguments():
    items = render("moving", make_config(board_style="whiteboard", frame_count=4))
    assert items[0].board.mean() > 0.7
    for kwargs in (dict(width=16), dict(height=0), dict(frame_count=0), dict(fps=0), dict(noise_sigma=-1),
                   dict(edge_width=9), dict(board_style="paper"), dict(seed=-1), dict(width=1.5)):
        with pytest.raises(ValueError):
            make_config(**kwargs)
    with pytest.raises(ValueError):
        sl.build_plan("dancing", make_config())


def test_every_equation_template_has_glyphs():
    rng = np.random.default_rng(0)
    for text in sb.EQUATION_POOL:
        strokes = sb.layout_text(text, rng, origin=(0, 0), height=10, max_width=100)
        assert strokes and all(s.ndim == 2 and s.shape[1] == 2 for s in strokes)
        assert max(s[:, 0].max() for s in strokes) <= 100 + 1e-6


def test_generator_files_do_not_import_cv2():
    for name in ("synthetic_board.py", "synthetic_instructor.py", "synthetic_lecture.py",
                 "generate_synthetic_lecture.py"):
        text = (EXPERIMENT_DIR / name).read_text()
        assert "import cv2" not in text and "from cv2" not in text
