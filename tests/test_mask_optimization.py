"""Independent output-contract checks for performance changes."""

import numpy as np
import pytest

from chalkboard_capture.core.components import label
from chalkboard_capture.video.mask import OfflineInstructorMasker, difference_mask, median_background, _temporal_median


def flood_reference(mask, connectivity):
    labels = np.zeros(mask.shape, np.int32)
    count = 0
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for y, x in np.ndindex(mask.shape):
        if not mask[y, x] or labels[y, x]:
            continue
        count += 1
        pending = [(y, x)]
        labels[y, x] = count
        while pending:
            row, col = pending.pop()
            for dy, dx in offsets:
                yy, xx = row+dy, col+dx
                if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1]:
                    if mask[yy, xx] and not labels[yy, xx]:
                        labels[yy, xx] = count
                        pending.append((yy, xx))
    return labels, count


@pytest.mark.parametrize("connectivity", [4, 8])
def test_all_three_by_three_masks_preserve_exact_raster_label_ids(connectivity):
    shifts = np.arange(9)
    for bits in range(512):
        mask = ((bits >> shifts) & 1).reshape(3, 3).astype(bool)
        expected, n = flood_reference(mask, connectivity)
        actual, found = label(mask, connectivity)
        np.testing.assert_array_equal(actual, expected)
        assert found == n and actual.dtype == np.int32


@pytest.mark.parametrize("shape", [(1, 17), (17, 1), (23, 31)])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_runs_checkerboard_and_noncontiguous_masks(shape, connectivity):
    rng = np.random.default_rng(81)
    masks = [rng.random(shape) < density for density in [0, .05, .5, .95, 1]]
    masks.append(np.indices(shape).sum(axis=0) % 2 == 0)
    for mask in masks:
        mask = mask[:, ::-1]
        original = mask.copy()
        expected, n = flood_reference(mask, connectivity)
        actual, found = label(mask, connectivity)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(mask, original)
        assert found == n


@pytest.mark.parametrize("dtype_a", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("dtype_b", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("threshold", [0, .08, .12, .18, 1])
def test_two_scratch_arrays_match_original_rgb_reduction(dtype_a, dtype_b, threshold):
    rng = np.random.default_rng(82)
    a = rng.random((13, 18, 3)).astype(dtype_a)[:, ::-2]
    b = rng.random((13, 18, 3)).astype(dtype_b)[:, ::-2]
    before_a, before_b = a.copy(), b.copy()
    expected = np.max(np.abs(a-b), axis=-1) > threshold
    np.testing.assert_array_equal(difference_mask(a, b, threshold), expected)
    np.testing.assert_array_equal(a, before_a)
    np.testing.assert_array_equal(b, before_b)


@pytest.mark.parametrize("count", [1, 3, 4, 20])
def test_owned_stack_median_matches_immutable_public_api(count):
    frames = np.random.default_rng(83).random((count, 5, 7, 3), dtype=np.float32)
    original = frames.copy()
    expected = median_background(frames)
    frames.flags.writeable = False
    np.testing.assert_array_equal(median_background(frames), expected)
    np.testing.assert_array_equal(_temporal_median(frames.copy(), overwrite_input=True), expected)
    np.testing.assert_array_equal(frames, original)
    assert not np.shares_memory(expected, frames)


def test_inplace_stack_partition_never_mutates_cached_frames():
    frames = [np.full((8, 8, 3), value, np.float32) for value in [.7, .2, .8, .1, .5, .3, .6]]
    originals = [frame.copy() for frame in frames]
    masker = OfflineInstructorMasker(lambda i: (i, frames[i]), fps=1, frame_count=7,
                                     step=1, processing_size=(8, 8), cache_size=7)
    masker.mask_frame(0, frames[0])
    cached = {i: array.copy() for i, (_, array) in masker._cache.items()}
    masker.mask_frame(1, frames[1])
    for i, before in cached.items():
        np.testing.assert_array_equal(masker._cache[i][1], before)
        assert not masker._cache[i][1].flags.writeable
    for actual, before in zip(frames, originals):
        np.testing.assert_array_equal(actual, before)
