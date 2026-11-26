"""Offline D2 contracts; no external data needed except optional old-artifact checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from chalkboard_capture.video import mask as module
from chalkboard_capture.video.mask import OfflineInstructorMasker


def make(frames, **kwargs):
    calls = []

    def reader(index):
        calls.append(index)
        return index, frames[index]

    options = dict(fps=1, frame_count=len(frames), step=1, processing_size=(8, 8))
    options.update(kwargs)
    return OfflineInstructorMasker(reader, **options), calls


@pytest.mark.parametrize("preset,kernels,ratio", [("P1", (3, 9, 5), .01), ("P2", (1, 15, 5), .02)])
def test_presets_and_copy_of_settings(preset, kernels, ratio):
    masker, _ = make(np.zeros((3, 8, 8, 3), np.float32), preset=preset, processing_size=(640, 360))
    settings = masker.settings
    assert settings["threshold"] == .12
    assert (settings["open_size"], settings["close_size"], settings["dilate_size"]) == kernels
    assert settings["min_area_ratio"] == ratio
    settings["open_size"] = 99
    assert masker.settings["open_size"] == kernels[0]


@pytest.mark.parametrize("preset,expected", [("P1", (3, 5, 3)), ("P2", (1, 9, 3))])
def test_custom_resolution_scales_kernel_radii_half_up(preset, expected):
    masker, _ = make(np.zeros((3, 8, 8, 3), np.float32), preset=preset, processing_size=(320, 180))
    settings = masker.settings
    assert (settings["open_size"], settings["close_size"], settings["dilate_size"]) == expected


@pytest.mark.parametrize("fps,step,start,count", [(25., 5, 0, 3605), (29.97002997, 5, 0, 2398), (2., 3, 7, 31)])
def test_uniform_sampling_matches_experiment_grid(fps, step, start, count):
    masker = OfflineInstructorMasker(lambda i: None, fps=fps, frame_count=count, step=step, start=start)
    grid = np.arange(start % step, count, step)
    for index in list(range(start, count, step))[::max(1, count // (step * 13))]:
        eligible = grid[(grid != index) & (np.abs(grid-index) <= 10*fps)]
        positions = np.rint(np.linspace(0, len(eligible)-1, min(20, len(eligible)))).astype(int)
        expected = tuple(eligible[positions]) if len(eligible) else ()
        assert masker.sample_indices(index) == expected
        assert index not in expected


def test_output_stop_does_not_truncate_background_source():
    masker, _ = make(np.zeros((11, 8, 8, 3), np.float32), start=5, stop=6)
    assert 0 in masker.sample_indices(5) and 10 in masker.sample_indices(5)
    assert masker.timeline["start"] == 5 and masker.timeline["stop"] == 6
    assert masker.timeline["sample_phase"] == 0


def test_first_and_last_use_available_samples_without_warmup():
    frames = np.zeros((3, 8, 8, 3), np.float32)
    masker, _ = make(frames)
    assert masker.sample_indices(0) == (1, 2)
    assert not masker(frames[0]).any()
    assert not masker(frames[1]).any()
    assert not masker(frames[2]).any()
    assert masker.last_sample_indices == (0, 1)
    assert masker.next_frame_index is None
    with pytest.raises(RuntimeError, match="all configured"):
        masker(frames[2])


def test_single_frame_source_is_conservatively_all_true():
    frames = np.zeros((1, 8, 8, 3), np.float32)
    masker, calls = make(frames)
    result = masker.mask_frame(0, frames[0])
    assert result.all() and result.dtype == np.bool_
    assert masker.last_background is None
    assert masker.last_sample_indices == ()
    assert calls == []


@pytest.mark.parametrize("preset", ["P1", "P2"])
def test_synthetic_moving_instructor_integration(preset):
    frames = np.zeros((7, 8, 8, 3), np.float32)
    frames[2, 1:3, 1:3] = 1
    frames[3, 5:7, 5:7] = 1
    original = frames.copy()
    masker, _ = make(frames, start=2, stop=5, preset=preset)
    # The first output still uses frame 1 as the previous input, outside output range.
    first = masker.mask_frame(2, frames[2])
    expected = np.zeros((8, 8), bool)
    expected[1:3, 1:3] = True
    np.testing.assert_array_equal(first, expected)
    expected[5:7, 5:7] = True
    np.testing.assert_array_equal(masker.mask_frame(3, frames[3]), expected)
    last = masker.mask_frame(4, frames[4])
    expected[1:3, 1:3] = False
    np.testing.assert_array_equal(last, expected)
    np.testing.assert_array_equal(frames, original)


def test_stationary_instructor_can_still_be_absorbed():
    frames = np.zeros((5, 8, 8, 3), np.float32)
    frames[:, 2:6, 2:6] = 1
    masker, _ = make(frames)
    assert not masker(frames[0]).any()


def run_sequence(frames, preset, **kwargs):
    masker, _ = make(frames, preset=preset, processing_size=frames.shape[1:3][::-1], **kwargs)
    return np.stack([masker.mask_frame(i, frame) for i, frame in enumerate(frames)])


def test_p3_acquires_holds_moves_and_releases_without_masking_writing():
    frames = np.full((34, 48, 64, 3), .2, np.float32)
    frames[4:26, 12:42, 8:24] = .85
    frames[26:30, 12:42, 33:49] = .85
    frames[26:, 23, 8:24] = .9
    p3 = run_sequence(frames, "P3")
    assert not p3[:3, :, 45:].any()
    assert p3[4:26, 15:37, 9:23].mean() > .90
    assert p3[26:30, 15:37, 34:48].all()
    assert not p3[31:].any()
    np.testing.assert_array_equal(run_sequence(frames, "P3"), p3)
    for preset in ("P1", "P2"):
        assert not run_sequence(frames, preset)[15].any()


def test_p3_does_not_acquire_without_board_evidence_or_from_a_thin_edit():
    frames = np.full((20, 32, 40, 3), .2, np.float32)
    frames[:, 5:29, 4:15] = .8
    frames[8:12, 7, 19:36] = .9
    masks = run_sequence(frames, "P3")
    assert not masks[:, 12:27, 6:13].any()
    assert not masks[9:12, 7, 19:36].any()


def test_p3_erasure_and_exposure_do_not_leave_a_persistent_body():
    frames = np.full((24, 32, 40, 3), .3, np.float32)
    frames[:6, 4:24, 6:25] = .85
    frames[13:] *= .45
    masks = run_sequence(frames, "P3")
    assert not masks[8:12].any()
    assert not masks[17:].any()


def test_p3_scene_reset_and_low_contrast_fallback():
    frames = np.full((24, 32, 40, 3), .2, np.float32)
    frames[3:10, 6:29, 8:22] = .65
    frames[12:, 5:28, 12:26] = .24
    together = run_sequence(frames, "P3", scene_boundaries=[12])
    np.testing.assert_array_equal(together[12:], run_sequence(frames[12:], "P3"))
    np.testing.assert_array_equal(together[12:], run_sequence(frames[12:], "P1"))


def test_p3_holds_when_scene_end_is_occluded_and_clothing_has_low_contrast():
    frames = np.full((42, 32, 48, 3), .3, np.float32)
    frames[16:, 4:29, 12:28] = .39
    frames[16:, 4:16, 12:28] = .8
    masks = run_sequence(frames, "P3")
    # The low-contrast torso is below P1's threshold, but the acquired
    # upper body must not disappear even when the final frame contains it.
    assert masks[20:, 5:15, 13:27].all()
    assert not run_sequence(frames, "P1")[-1].any()


def test_p3_anchor_reader_failure_is_retryable():
    frames = np.zeros((18, 8, 8, 3), np.float32)
    fail = True
    def read(index):
        if index == 17 and fail:
            raise OSError("anchor unavailable")
        return index, frames[index]
    masker = OfflineInstructorMasker(read, fps=1, frame_count=18, step=1,
                                    processing_size=(8, 8), preset="P3")
    with pytest.raises(OSError, match="anchor unavailable"):
        masker.mask_frame(0, frames[0])
    assert masker.next_frame_index == 0
    fail = False
    assert not masker.mask_frame(0, frames[0]).any()


@pytest.fixture
def revealed_board_sequence():
    frames = np.full((32, 48, 64, 3), .2, np.float32)
    gt = np.zeros(frames.shape[:3], bool)
    gt[4:27, 8:40, 10:38] = True
    # A change in arm position exposes a small patch of previously seen board.
    gt[7:27, 15:19, 18:23] = False
    frames[gt] = .8
    # Similar to the board, but not corroborated by the independent end frame.
    frames[4:27, 26:30, 20:24] = .25
    pred = run_sequence(frames, "P3", fps=1)
    return pred, gt


def test_p3_preserves_stationary_torso_and_board_like_shirt(revealed_board_sequence):
    pred, gt = revealed_board_sequence
    assert pred[6:27][gt[6:27]].all()
    assert not pred[28:].any()


@pytest.mark.xfail(strict=True, reason="Cleanup refills returned board; unconditional final veto loses instructor pixels")
def test_p3_cleanup_leaves_revealed_board_unmasked(revealed_board_sequence):
    pred, gt = revealed_board_sequence
    np.testing.assert_array_equal(pred[7:27, 15:19, 18:23], gt[7:27, 15:19, 18:23])


def test_resizing_returns_native_shape_dtype_and_does_not_modify_input():
    frames = np.zeros((5, 16, 24, 3), np.float32)
    frames[2, 4:12, 8:16] = 1
    original = frames.copy()
    masker, _ = make(frames, start=2, stop=3, processing_size=(12, 8))
    result = masker.mask_frame(2, frames[2])
    assert result.shape == (16, 24) and result.dtype == np.bool_
    assert result[4:12, 8:16].all()
    np.testing.assert_array_equal(frames, original)
    assert not np.shares_memory(result, frames)


def test_noncontiguous_input_and_provider_buffer_reuse_are_safe():
    frames = np.zeros((4, 8, 8, 3), np.float32)
    frames[1, 2:6, 2:6] = 1
    buffer = np.empty((8, 8, 3), np.float32)

    def reader(index):
        buffer[:] = frames[index]
        return index, buffer

    masker = OfflineInstructorMasker(reader, fps=1, frame_count=4, step=1, processing_size=(8, 8))
    supplied = frames[0, :, ::-1].copy()[:, ::-1]
    masker.mask_frame(0, supplied)
    supplied.fill(.75)
    buffer.fill(.5)
    np.testing.assert_array_equal(masker._prev, np.zeros((8, 8, 3), np.float32))
    assert masker.mask_frame(1, frames[1])[2:6, 2:6].all()


def test_cache_limit_and_processed_bytes():
    frames = np.zeros((12, 8, 8, 3), np.float32)
    masker, _ = make(frames, cache_size=2, max_samples=5)
    for index, frame in enumerate(frames):
        masker.mask_frame(index, frame)
        assert masker.cache_info["size"] <= 2
        assert masker.cache_info["bytes"] <= 2*8*8*3*4
        assert masker.cache_info["capacity_bytes"] == 2*8*8*3*4
        assert len(masker.last_sample_indices) <= 5


def test_cached_sources_are_reused_and_background_diagnostics_are_copies():
    frames = np.zeros((3, 8, 8, 3), np.float32)
    masker, calls = make(frames, cache_size=3)
    masker.mask_frame(0, frames[0])
    assert calls == [1, 2]
    background = masker.last_background
    background.fill(1)
    masker.mask_frame(1, frames[1])
    assert calls == [1, 2]
    assert not masker.last_background.any()


def test_explicit_index_omission_reordering_and_exhaustion():
    frames = np.zeros((8, 8, 8, 3), np.float32)
    masker, _ = make(frames, step=2, start=2, stop=7)
    with pytest.raises(ValueError, match="expected original frame 2"):
        masker.mask_frame(4, frames[4])
    masker.mask_frame(2, frames[2])
    with pytest.raises(ValueError, match="expected original frame 4"):
        masker.mask_frame(2, frames[2])
    masker.mask_frame(4, frames[4])
    masker.mask_frame(6, frames[6])
    assert masker.processed_count == 3 and masker.next_frame_index is None


def test_callable_detects_wrong_frame_content_without_advancing():
    frames = np.zeros((3, 8, 8, 3), np.float32)
    frames[1] = 1
    masker, _ = make(frames)
    with pytest.raises(ValueError, match="does not match"):
        masker(frames[1])
    assert masker.next_frame_index == 0 and masker.processed_count == 0
    masker(frames[0])
    assert masker.next_frame_index == 1


def test_scene_samples_and_previous_difference_do_not_cross_cut():
    frames = np.zeros((8, 8, 8, 3), np.float32)
    frames[4:] = 1
    masker, _ = make(frames, start=3, stop=5, scene_boundaries=[0, 4, 8])
    assert masker.sample_indices(3) == (0, 1, 2)
    assert masker.sample_indices(4) == (5, 6, 7)
    assert not masker.mask_frame(3, frames[3]).any()
    assert not masker.mask_frame(4, frames[4]).any()


def test_one_frame_scene_has_no_background_but_next_scene_recovers():
    frames = np.zeros((6, 8, 8, 3), np.float32)
    masker, _ = make(frames, start=3, stop=5, scene_boundaries=[3, 4])
    assert masker.mask_frame(3, frames[3]).all()
    assert masker.last_sample_indices == ()
    assert not masker.mask_frame(4, frames[4]).any()


@pytest.mark.parametrize("invalid", [None, np.zeros((8, 8), np.float32), np.zeros((8, 8, 3), np.float64),
                                    np.full((8, 8, 3), np.nan, np.float32), np.full((8, 8, 3), 1.1, np.float32),
                                    np.zeros((7, 8, 3), np.float32)])
def test_bad_input_preserves_sequence_and_previous_state(invalid):
    frames = np.zeros((4, 8, 8, 3), np.float32)
    masker, _ = make(frames)
    masker.mask_frame(0, frames[0])
    previous = masker._prev
    with pytest.raises((TypeError, ValueError)):
        masker.mask_frame(1, invalid)
    assert masker.next_frame_index == 1 and masker.processed_count == 1
    assert masker._prev is previous
    assert not masker.mask_frame(1, frames[1]).any()


@pytest.mark.parametrize("bad", ["wrong_index", "wrong_shape", "bad_range", "not_tuple"])
def test_reader_failure_can_be_retried_without_sequence_corruption(bad):
    frames = np.zeros((4, 8, 8, 3), np.float32)
    broken = True

    def reader(index):
        if broken:
            if bad == "wrong_index": return index+1, frames[index]
            if bad == "wrong_shape": return index, np.zeros((4, 4, 3), np.float32)
            if bad == "bad_range": return index, np.full((8, 8, 3), np.inf, np.float32)
            return frames[index]
        return index, frames[index]

    masker = OfflineInstructorMasker(reader, fps=1, frame_count=4, step=1, processing_size=(8, 8))
    with pytest.raises((ValueError, TypeError)):
        masker.mask_frame(0, frames[0])
    assert masker.next_frame_index == 0 and masker._prev is None
    broken = False
    assert not masker.mask_frame(0, frames[0]).any()


def test_failed_cleanup_does_not_advance(monkeypatch):
    frames = np.zeros((4, 8, 8, 3), np.float32)
    masker, _ = make(frames)

    def failure(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    with monkeypatch.context() as patch:
        patch.setattr(module, "clean_mask", failure)
        with pytest.raises(RuntimeError, match="synthetic"):
            masker.mask_frame(0, frames[0])
    assert masker.processed_count == 0 and masker.next_frame_index == 0
    assert not masker.mask_frame(0, frames[0]).any()


@pytest.mark.parametrize("kwargs", [
    {"fps": 0}, {"fps": True}, {"fps": np.nan}, {"fps": np.inf},
    {"fps": 1e308, "radius_seconds": 1e308},
    {"frame_count": 0}, {"frame_count": 3.0}, {"step": 0}, {"step": True},
    {"start": -1}, {"start": 4}, {"stop": 0}, {"stop": 5},
    {"radius_seconds": 0}, {"radius_seconds": np.nan},
    {"max_samples": 0}, {"max_samples": 21}, {"max_samples": 2.0},
    {"cache_size": 0}, {"preset": "unknown"}, {"preset": None},
    {"processing_size": (0, 8)}, {"processing_size": (8,)}, {"processing_size": "640x360"},
    {"scene_boundaries": [2, 1]}, {"scene_boundaries": [2, 2]},
    {"scene_boundaries": [-1]}, {"scene_boundaries": [5]}, {"scene_boundaries": None},
])
def test_invalid_constructor_parameters(kwargs):
    with pytest.raises((TypeError, ValueError)):
        make(np.zeros((4, 8, 8, 3), np.float32), **kwargs)


def test_non_callable_reader():
    with pytest.raises(TypeError, match="callable"):
        OfflineInstructorMasker(None, fps=1, frame_count=3)


@pytest.mark.parametrize("index", [-1, 1, 10, True, 2.0])
def test_invalid_sample_query(index):
    masker, _ = make(np.zeros((10, 8, 8, 3), np.float32), step=2)
    with pytest.raises(ValueError):
        masker.sample_indices(index)


def test_distinct_video_instances_have_no_shared_cache_or_previous():
    a = np.zeros((4, 8, 8, 3), np.float32)
    b = np.ones_like(a)
    first, _ = make(a)
    second, _ = make(b)
    first.mask_frame(0, a[0])
    assert second.processed_count == 0 and second.cache_info["size"] == 0
    second.mask_frame(0, b[0])
    assert not first.last_background.any() and second.last_background.all()


@pytest.mark.parametrize("folder,index,preset,prefix", [
    ("clipA_bidirectional", 140, "P1", "D2"),
    ("clipB_bidirectional", 2100, "P1", "D2"),
    ("lecturemath_validation/short", 3250, "P2", "P2"),
    ("lecturemath_validation/long", 19180, "P2", "P2"),
])
def test_optional_saved_experiment_regression(folder, index, preset, prefix):
    from chalkboard_capture import io

    root = Path(__file__).resolve().parents[1] / "outputs/stage3/mask" / folder
    if not (root / "summary.json").exists():
        pytest.skip("optional local experiment artifacts are not installed")
    meta = json.loads((root / "summary.json").read_text())
    width = 5 if "lecturemath" in folder else 4
    target = root / f"f{index:0{width}d}"

    def reader(i):
        return i, io.read_image(root / "sample_cache" / f"f{i:0{width}d}.png")

    masker = OfflineInstructorMasker(reader, fps=meta["video"]["fps"], frame_count=meta["video"]["frame_count"],
                                    step=5, start=index, stop=index+1, preset=preset)
    result = masker.mask_frame(index, io.read_image(target / "input.png"))
    expected = io.read_image(target / f"{prefix}_mask.png")[..., 0] > .5
    np.testing.assert_array_equal(result, expected)
