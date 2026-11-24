"""Synthetic checks for temporal background estimation and RGB differences."""

import numpy as np
import pytest

from chalkboard_capture.video import mask as mask_module
from chalkboard_capture.video.mask import InstructorMasker, clean_mask, difference_mask, median_background


def test_median_identical_frames():
    background = np.random.default_rng(12).random((4, 6, 3), dtype=np.float32)
    frames = np.repeat(background[None], 5, axis=0)
    original = frames.copy()
    result = median_background(frames)
    np.testing.assert_array_equal(result, background)
    np.testing.assert_array_equal(frames, original)
    assert result.shape == background.shape
    assert result.dtype == np.float32
    assert not np.shares_memory(result, frames)


@pytest.mark.parametrize("values,expected", [
    ([0.75, 0.0, 0.25], 0.25),
    ([1.0, 0.0, 0.75, 0.25], 0.5),
    ([0.25], 0.25),
])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_median_odd_even_and_single_frame(values, expected, dtype):
    frames = np.broadcast_to(np.array(values, dtype=dtype)[:, None, None, None], (len(values), 2, 3, 3))
    original = frames.copy()
    result = median_background(frames)
    np.testing.assert_array_equal(result, np.full((2, 3, 3), expected, np.float32))
    np.testing.assert_array_equal(frames, original)
    assert result.dtype == np.float32


def test_median_recovers_background_with_moving_instructor():
    background = np.random.default_rng(1).random((4, 10, 3), dtype=np.float32) * 0.25
    frames = np.repeat(background[None], 5, axis=0)
    for index in range(5):
        frames[index, 1:4, 2 * index:2 * index + 2] = [1.0, 0.75, 0.5]
    original = frames.copy()
    np.testing.assert_array_equal(median_background(frames), background)
    np.testing.assert_array_equal(frames, original)


def test_median_instructor_in_minority_of_frames():
    frames = np.full((5, 4, 4, 3), 0.25, dtype=np.float32)
    frames[:2, 1:3, 1:3] = 0.75
    np.testing.assert_array_equal(median_background(frames), np.full((4, 4, 3), 0.25, np.float32))


@pytest.mark.parametrize("count,covered,expected", [(4, 2, 0.5), (5, 3, 0.75)])
def test_median_limit_at_half_or_majority_occlusion(count, covered, expected):
    frames = np.full((count, 4, 4, 3), 0.25, dtype=np.float32)
    frames[:covered, 1:3, 1:3] = 0.75
    background = median_background(frames)
    np.testing.assert_array_equal(background[1:3, 1:3], np.full((2, 2, 3), expected, np.float32))
    np.testing.assert_array_equal(background[0], np.full((4, 3), 0.25, np.float32))


@pytest.mark.parametrize("shape", [(0, 2, 3, 3), (2, 0, 3, 3), (2, 3, 0, 3), (2, 3, 3), (2, 3, 3, 1)])
def test_median_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        median_background(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_median_invalid_values(value):
    frames = np.zeros((3, 2, 2, 3), dtype=np.float32)
    frames[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="finite values"):
        median_background(frames)


def test_median_rejects_non_array_and_integer_input():
    with pytest.raises(TypeError, match="NumPy array"):
        median_background([])
    with pytest.raises(TypeError, match="floating-point"):
        median_background(np.zeros((3, 2, 2, 3), dtype=np.uint8))


def test_median_preserves_channel_values():
    frames = np.array([[[[0.0, 0.5, 1.0]]], [[[0.25, 0.75, 0.5]]], [[[0.5, 0.0, 0.75]]]], dtype=np.float32)
    np.testing.assert_array_equal(median_background(frames), [[[0.25, 0.5, 0.75]]])


def test_difference_identical_images():
    image = np.random.default_rng(3).random((4, 5, 3), dtype=np.float32)
    result = difference_mask(image, image)
    np.testing.assert_array_equal(result, np.zeros((4, 5), dtype=bool))
    assert result.shape == (4, 5)
    assert result.dtype == np.bool_


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_difference_single_channel_and_input_immutability(channel):
    a = np.zeros((3, 4, 3), dtype=np.float32)
    b = a.copy()
    b[1, 2, channel] = 0.25
    a_before, b_before = a.copy(), b.copy()
    expected = np.zeros((3, 4), dtype=bool)
    expected[1, 2] = True
    np.testing.assert_array_equal(difference_mask(a, b), expected)
    np.testing.assert_array_equal(difference_mask(b, a), expected)
    np.testing.assert_array_equal(a, a_before)
    np.testing.assert_array_equal(b, b_before)


def test_difference_threshold_is_strict():
    a = np.zeros((1, 3, 3), dtype=np.float32)
    b = a.copy()
    b[0, :, 0] = [0.0625, 0.125, 0.25]
    # Binary-exact fractions isolate > semantics from decimal roundoff.
    np.testing.assert_array_equal(difference_mask(a, b, 0.125), [[False, False, True]])


@pytest.mark.parametrize("threshold,expected", [(0, True), (1, False), (np.float32(0.5), True)])
def test_difference_threshold_endpoints(threshold, expected):
    a = np.zeros((1, 1, 3), dtype=np.float32)
    np.testing.assert_array_equal(difference_mask(a, np.ones_like(a), threshold), [[expected]])


def test_difference_noncontiguous_mixed_float_inputs():
    a = np.zeros((3, 6, 3), dtype=np.float32)[:, ::2]
    b = np.full(a.shape, 0.25, dtype=np.float64)
    np.testing.assert_array_equal(difference_mask(a, b), np.ones((3, 3), dtype=bool))


@pytest.mark.parametrize("shape", [(0, 3, 3), (3, 0, 3), (3, 3), (3, 3, 1), (1, 3, 3, 3)])
def test_difference_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        difference_mask(np.zeros(shape, np.float32), np.zeros((3, 3, 3), np.float32))


def test_difference_rejects_broadcastable_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        difference_mask(np.zeros((1, 3, 3), np.float32), np.zeros((2, 3, 3), np.float32))


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf, -np.inf, True, np.bool_(False), "0.12", None, [0.12], 0.12j])
def test_difference_invalid_threshold(threshold):
    a = np.zeros((2, 2, 3), np.float32)
    with pytest.raises(ValueError, match="threshold"):
        difference_mask(a, a, threshold)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("invalid_side", [0, 1])
def test_difference_invalid_values(value, invalid_side):
    images = [np.zeros((2, 2, 3), np.float32), np.zeros((2, 2, 3), np.float32)]
    images[invalid_side][0, 0, 0] = value
    with pytest.raises(ValueError, match="finite values"):
        difference_mask(*images)


@pytest.mark.parametrize("invalid_side", [0, 1])
def test_difference_rejects_non_array_and_integer_inputs(invalid_side):
    images = [np.zeros((2, 2, 3), np.float32), np.zeros((2, 2, 3), np.float32)]
    images[invalid_side] = []
    with pytest.raises(TypeError, match="NumPy arrays"):
        difference_mask(*images)
    images[invalid_side] = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(TypeError, match="floating-point"):
        difference_mask(*images)


def test_clean_removes_thin_writing_and_noise_preserves_body():
    mask = np.zeros((25, 30), dtype=bool)
    mask[8:18, 12:23] = True
    mask[3, 2:20] = True
    mask[4:20, 3] = True
    mask[22, 26] = True
    expected = np.zeros_like(mask)
    expected[8:18, 12:23] = True
    original = mask.copy()
    result = clean_mask(mask, open_size=3, close_size=1, min_area_ratio=0, dilate_size=1)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(mask, original)
    assert result.shape == mask.shape
    assert result.dtype == np.bool_
    assert not np.shares_memory(result, mask)


def test_clean_fills_large_enclosed_hole():
    mask = np.zeros((17, 17), dtype=bool)
    mask[3:14, 3:14] = True
    mask[6:11, 6:11] = False
    expected = np.zeros_like(mask)
    expected[3:14, 3:14] = True
    np.testing.assert_array_equal(
        clean_mask(mask, open_size=1, close_size=1, min_area_ratio=0, dilate_size=1), expected
    )


@pytest.mark.parametrize("close_size,connected", [(1, False), (3, True)])
def test_clean_closing_connects_broken_regions(close_size, connected):
    mask = np.zeros((15, 19), dtype=bool)
    mask[4:11, 3:8] = True
    mask[4:11, 9:14] = True
    expected = mask.copy()
    if connected:
        expected[4:11, 8] = True
    result = clean_mask(mask, open_size=1, close_size=close_size, min_area_ratio=0, dilate_size=1)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dilate_size,radius", [(1, 0), (3, 1), (5, 2)])
def test_clean_dilation_expands_boundary(dilate_size, radius):
    mask = np.zeros((15, 15), dtype=bool)
    mask[5:10, 5:10] = True
    expected = np.zeros_like(mask)
    expected[5-radius:10+radius, 5-radius:10+radius] = True
    result = clean_mask(mask, open_size=1, close_size=1, min_area_ratio=0, dilate_size=dilate_size)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("corner", [(False, False), (False, True), (True, False), (True, True)])
def test_clean_body_at_image_edges(corner):
    mask = np.zeros((15, 17), dtype=bool)
    mask[:6, :7] = True
    expected = np.zeros_like(mask)
    expected[:7, :8] = True
    if corner[0]:
        mask, expected = mask[::-1], expected[::-1]
    if corner[1]:
        mask, expected = mask[:, ::-1], expected[:, ::-1]
    original = mask.copy()
    result = clean_mask(mask, open_size=3, close_size=3, min_area_ratio=0.05, dilate_size=3)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize("value", [False, True])
def test_clean_uniform_masks_with_defaults(value):
    mask = np.full((7, 9), value, dtype=bool)
    result = clean_mask(mask)
    np.testing.assert_array_equal(result, mask)
    assert result.dtype == np.bool_


def test_clean_keeps_multiple_large_components():
    mask = np.zeros((20, 30), dtype=bool)
    mask[2:7, 2:7] = True
    mask[10:17, 20:27] = True
    mask[17:19, 2:4] = True
    expected = mask.copy()
    expected[17:19, 2:4] = False
    result = clean_mask(mask, open_size=1, close_size=1, min_area_ratio=0.02, dilate_size=1)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("ratio,kept", [(0, True), (0.06, True), (0.061, False), (1, False)])
def test_clean_area_ratio_uses_full_image_and_rounds_up(ratio, kept):
    mask = np.zeros((10, 10), dtype=bool)
    mask[3:5, 3:6] = True  # Exactly 6 percent of the image.
    result = clean_mask(mask, open_size=1, close_size=1, min_area_ratio=ratio, dilate_size=1)
    np.testing.assert_array_equal(result, mask if kept else np.zeros_like(mask))


def test_clean_removes_small_component_before_filling_or_expanding():
    mask = np.zeros((15, 15), dtype=bool)
    mask[3:10, 3:10] = True
    mask[4:9, 4:9] = False  # Ring area 24; filled area 49.
    result = clean_mask(mask, open_size=1, close_size=1, min_area_ratio=0.15, dilate_size=3)
    assert not result.any()  # ceil(225 * 0.15) = 34, applied before filling.


def test_clean_does_not_fill_background_connected_to_border():
    mask = np.ones((11, 11), dtype=bool)
    mask[:7, 5] = False
    np.testing.assert_array_equal(
        clean_mask(mask, open_size=1, close_size=1, min_area_ratio=0, dilate_size=1), mask
    )


def test_clean_accepts_numpy_scalar_parameters():
    mask = np.ones((5, 5), dtype=bool)
    np.testing.assert_array_equal(
        clean_mask(mask, np.int64(1), np.int32(1), np.float32(1), np.int64(1)), mask
    )


@pytest.mark.parametrize("parameter", ["open_size", "close_size", "dilate_size"])
@pytest.mark.parametrize("size", [0, -1, 2, 3.0, True, np.bool_(False), "3", None])
def test_clean_invalid_kernel_sizes(parameter, size):
    with pytest.raises(ValueError, match=parameter):
        clean_mask(np.zeros((5, 5), dtype=bool), **{parameter: size})


@pytest.mark.parametrize("ratio", [-0.1, 1.1, np.nan, np.inf, -np.inf, True, np.bool_(False), "0.01", None, [0.01], 0.01j])
def test_clean_invalid_area_ratio(ratio):
    with pytest.raises(ValueError, match="min_area_ratio"):
        clean_mask(np.zeros((5, 5), dtype=bool), min_area_ratio=ratio)


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (5,), (5, 5, 1)])
def test_clean_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        clean_mask(np.zeros(shape, dtype=bool))


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_clean_rejects_non_bool_input(dtype):
    with pytest.raises(TypeError, match="bool dtype"):
        clean_mask(np.zeros((5, 5), dtype=dtype))


def test_clean_rejects_non_array_input():
    with pytest.raises(TypeError, match="NumPy array"):
        clean_mask([[False, True]])


def test_masker_defaults():
    masker = InstructorMasker()
    assert (masker.window, masker.sample_every, masker.threshold) == (30, 10, 0.12)
    assert masker._buffer.maxlen == 30
    assert masker._count == 0
    assert masker._prev is None
    assert masker._background is None


def test_masker_first_frame_and_warmup():
    masker = InstructorMasker(window=3, sample_every=2)
    frame = np.zeros((5, 7, 3), dtype=np.float32)
    original = frame.copy()
    for call in range(1, 6):
        result = masker(frame)
        assert result.shape == (5, 7)
        assert result.dtype == np.bool_
        assert result.all()
        assert len(masker._buffer) == (call + 1) // 2
        assert (masker._background is not None) == (call == 5)
    assert not masker(frame).any()  # First normal call is 6, not 5.
    np.testing.assert_array_equal(frame, original)


def test_masker_sampling_buffer_limit_and_background_cache(monkeypatch):
    masker = InstructorMasker(window=3, sample_every=2)
    median_calls = []
    stack_calls = []
    original_median = mask_module.median_background
    original_stack = np.stack

    def record_median(frames):
        median_calls.append(frames.copy())
        return original_median(frames)

    def record_stack(*args, **kwargs):
        stack_calls.append(True)
        return original_stack(*args, **kwargs)

    monkeypatch.setattr(mask_module, "median_background", record_median)
    monkeypatch.setattr(mask_module.np, "stack", record_stack)
    previous_background = None
    for index in range(8):
        masker(np.full((3, 4, 3), index / 8, dtype=np.float32))
        assert len(masker._buffer) == min(3, index // 2 + 1)
        assert masker._buffer.maxlen == 3
        if index in (5, 7):
            assert masker._background is previous_background
        previous_background = masker._background
    assert len(median_calls) == len(stack_calls) == 2  # Calls 5 and 7 only.
    np.testing.assert_array_equal(median_calls[0][:, 0, 0, 0], [0, 0.25, 0.5])
    np.testing.assert_array_equal(median_calls[1][:, 0, 0, 0], [0.25, 0.5, 0.75])
    np.testing.assert_array_equal(masker._background, np.full((3, 4, 3), 0.5, np.float32))


def test_masker_combines_background_and_previous_frame_differences(monkeypatch):
    # Isolate combination from morphology; other tests exercise real cleanup.
    received = []

    def record_raw_mask(changed):
        received.append(changed.copy())
        return changed.copy()

    monkeypatch.setattr(mask_module, "clean_mask", record_raw_mask)
    masker = InstructorMasker(window=1, sample_every=10, threshold=0.25)
    background = np.zeros((2, 3, 3), dtype=np.float32)
    masker(background)
    first = background.copy()
    first[0, 0, 0] = 0.5
    np.testing.assert_array_equal(masker(first), [[True, False, False], [False, False, False]])
    second = background.copy()
    second[0, 1, 2] = 0.5
    # Old location differs only from previous frame; new location from background.
    np.testing.assert_array_equal(masker(second), [[True, True, False], [False, False, False]])
    # Stationary foreground still differs from the cached background.
    np.testing.assert_array_equal(masker(second), [[False, True, False], [False, False, False]])
    assert len(received) == 3


def test_masker_current_sample_is_used_only_on_next_call():
    masker = InstructorMasker(window=1, sample_every=2)
    empty = np.zeros((3, 4, 3), dtype=np.float32)
    foreground = np.ones_like(empty)
    assert masker(empty).all()
    assert masker(foreground).all()
    assert masker(foreground).all()  # Previous is identical; old background detects it.
    np.testing.assert_array_equal(masker._background, foreground)
    assert not masker(foreground).any()  # Absorbed by window=1 on preceding call.


def test_masker_owns_buffer_and_previous_frame_when_input_is_reused():
    masker = InstructorMasker(window=2, sample_every=2)
    frame = np.full((3, 4, 3), 0.25, dtype=np.float32)
    masker(frame)
    assert not np.shares_memory(masker._prev, frame)
    assert not np.shares_memory(masker._buffer[0], frame)
    frame.fill(0.75)
    np.testing.assert_array_equal(masker._buffer[0], np.full(frame.shape, 0.25, np.float32))
    np.testing.assert_array_equal(masker._prev, np.full(frame.shape, 0.25, np.float32))
    masker(frame)  # Unsampled calls must still update _prev.
    frame.fill(0.5)
    np.testing.assert_array_equal(masker._prev, np.full(frame.shape, 0.75, np.float32))
    np.testing.assert_array_equal(masker._buffer[0], np.full(frame.shape, 0.25, np.float32))
    masker(frame)
    frame.fill(1)
    np.testing.assert_array_equal(masker._background, np.full(frame.shape, 0.375, np.float32))
    np.testing.assert_array_equal(masker._buffer[1], np.full(frame.shape, 0.5, np.float32))


def test_masker_moving_and_stationary_instructor_integration():
    # Keep synthetic dimensions large enough for unmodified default cleanup.
    masker = InstructorMasker(window=3, sample_every=10)
    board = np.zeros((64, 96, 3), dtype=np.float32)
    for _ in range(22):
        result = masker(board)
    assert not result.any()
    expected = np.zeros(board.shape[:2], dtype=bool)
    expected[17:43, 17:43] = True
    for x in (24, 29, 29):
        frame = board.copy()
        frame[24:36, x:x + 12] = [0.8, 0.6, 0.4]
        original = frame.copy()
        result = masker(frame)
        assert result.dtype == np.bool_
        assert result.shape == board.shape[:2]
        assert result[24:36, x:x + 12].all()
        np.testing.assert_array_equal(frame, original)
        if x == 24:
            np.testing.assert_array_equal(result, expected)
    # Final stationary frame remains detectable through background difference.
    assert result[24:36, 29:41].all()


def test_masker_stationary_instructor_during_warmup_is_not_identifiable():
    masker = InstructorMasker(window=3, sample_every=1)
    frame = np.zeros((9, 11, 3), dtype=np.float32)
    frame[2:7, 3:8] = 1
    for _ in range(3):
        assert masker(frame).all()
    assert not masker(frame).any()  # Full buffer does not guarantee a clean background.


@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("invalid", [
    None, np.zeros((3, 4), np.float32), np.zeros((3, 4, 1), np.float32),
    np.zeros((0, 4, 3), np.float32), np.zeros((3, 4, 3), np.float64),
    np.zeros((3, 4, 3), np.uint8), np.full((3, 4, 3), np.nan, np.float32),
    np.full((3, 4, 3), np.inf, np.float32), np.full((3, 4, 3), -0.1, np.float32),
    np.full((3, 4, 3), 1.1, np.float32), np.zeros((4, 4, 3), np.float32),
])
def test_masker_invalid_frame_preserves_state(ready, invalid):
    masker = InstructorMasker(window=1 if ready else 3, sample_every=1)
    frame = np.zeros((3, 4, 3), np.float32)
    masker(frame)
    before = (masker._count, masker._prev, masker._buffer, masker._background)
    with pytest.raises((TypeError, ValueError)):
        masker(invalid)
    assert masker._count == before[0]
    assert masker._prev is before[1]
    assert masker._buffer is before[2]
    assert masker._background is before[3]
    masker(frame)
    assert masker._count == before[0] + 1


def test_masker_invalid_first_frame_does_not_start_sampling():
    masker = InstructorMasker(window=1, sample_every=2)
    with pytest.raises(ValueError):
        masker(np.full((2, 3, 3), np.nan, np.float32))
    assert masker._count == 0
    assert not masker._buffer
    assert masker._prev is masker._background is None
    assert masker(np.zeros((2, 3, 3), np.float32)).all()


def test_masker_failed_background_update_does_not_commit_state(monkeypatch):
    masker = InstructorMasker(window=2, sample_every=1)
    frame = np.zeros((3, 4, 3), np.float32)
    masker(frame)
    before = (masker._prev, masker._buffer)

    def fail_update(frames):
        raise RuntimeError("simulated background failure")

    monkeypatch.setattr(mask_module, "median_background", fail_update)
    with pytest.raises(RuntimeError, match="simulated"):
        masker(frame)
    assert masker._count == 1
    assert masker._prev is before[0]
    assert masker._buffer is before[1]
    assert masker._background is None


@pytest.mark.parametrize("parameter", ["window", "sample_every"])
@pytest.mark.parametrize("value", [0, -1, 1.0, True, np.bool_(False), "3", None])
def test_masker_invalid_sampling_parameters(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        InstructorMasker(**{parameter: value})


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf, True, "0.12", None])
def test_masker_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        InstructorMasker(threshold=threshold)


def test_masker_numpy_integer_configuration_and_noncontiguous_frame():
    masker = InstructorMasker(window=np.int64(1), sample_every=np.int32(1), threshold=np.float32(0.12))
    frame = np.zeros((3, 8, 3), np.float32)[:, ::2]
    assert masker(frame).all()
    assert not masker(frame).any()
