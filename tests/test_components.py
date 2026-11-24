"""Connected components and their consumers, checked with small exact examples."""

from collections import deque

import numpy as np
import pytest

from chalkboard_capture.core import components


def _bfs_reference(mask, connectivity):
    """Independent test oracle; production labeling uses Union-Find."""
    result = np.zeros(mask.shape, dtype=np.int32)
    n = 0
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for y, x in np.ndindex(mask.shape):
        if not mask[y, x] or result[y, x]:
            continue
        n += 1
        result[y, x] = n
        queue = deque([(y, x)])
        while queue:
            row, col = queue.popleft()
            for dy, dx in offsets:
                ny, nx = row + dy, col + dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]:
                    if mask[ny, nx] and not result[ny, nx]:
                        result[ny, nx] = n
                        queue.append((ny, nx))
    return result, n


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("value", [False, True])
def test_uniform_masks(connectivity, value):
    mask = np.full((4, 6), value, dtype=bool)
    labels, n = components.label(mask, connectivity)
    np.testing.assert_array_equal(labels, np.full(mask.shape, int(value), dtype=np.int32))
    assert labels.dtype == np.int32
    assert n == int(value)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_single_pixel_and_separate_regions(connectivity):
    mask = np.zeros((7, 10), dtype=bool)
    mask[0, 0] = True
    mask[2:4, 3:5] = True
    mask[5:7, 8:10] = True
    original = mask.copy()
    labels, n = components.label(mask, connectivity)
    expected, _ = _bfs_reference(mask, connectivity)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(mask, original)
    np.testing.assert_array_equal(np.unique(labels), np.arange(4))
    assert labels.shape == mask.shape
    assert labels.dtype == np.int32
    assert n == 3
    assert not np.shares_memory(labels, mask)


@pytest.mark.parametrize("connectivity,expected_n", [(4, 5), (8, 1)])
def test_diagonal(connectivity, expected_n):
    mask = np.eye(5, dtype=bool)
    labels, n = components.label(mask, connectivity)
    assert n == expected_n
    np.testing.assert_array_equal(labels > 0, mask)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_transitive_equivalences(connectivity):
    # Multiple provisional labels join through bridges on later rows.
    mask = np.array([
        [1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [0, 0, 1, 0, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 1],
    ], dtype=bool)
    labels, n = components.label(mask, connectivity)
    expected, _ = _bfs_reference(mask, connectivity)
    np.testing.assert_array_equal(labels, expected)
    assert n == 3


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("density", [0.1, 0.5, 0.9])
def test_random_masks_against_independent_reference(connectivity, density):
    rng = np.random.default_rng(24)
    for _ in range(10):
        mask = (rng.random((17, 23)) < density)[:, ::-1]
        original = mask.copy()
        labels, n = components.label(mask, connectivity)
        expected, expected_n = _bfs_reference(mask, connectivity)
        np.testing.assert_array_equal(labels, expected)
        np.testing.assert_array_equal(mask, original)
        assert n == expected_n
        assert labels.dtype == np.int32
        np.testing.assert_array_equal(np.unique(labels[mask]), np.arange(1, n + 1))


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0), (1, 1)])
def test_empty_or_single_false_pixel(shape):
    labels, n = components.label(np.zeros(shape, dtype=bool))
    assert labels.shape == shape
    assert labels.dtype == np.int32
    assert n == 0


def test_areas_counts_background_and_missing_labels():
    labels = np.array([[0, 1, 1], [0, 3, 3]], dtype=np.int32)
    np.testing.assert_array_equal(components.areas(labels, 3), [2, 2, 0, 2])


def test_remove_small_keeps_exact_threshold():
    mask = np.zeros((6, 8), dtype=bool)
    mask[0, 0] = True
    mask[2, 2:4] = True
    mask[4:6, 5:8] = True
    expected = mask.copy()
    expected[0, 0] = False
    result = components.remove_small(mask, min_area=2)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.bool_
    assert mask[0, 0]


@pytest.mark.parametrize("connectivity,expected", [(4, False), (8, True)])
def test_remove_small_respects_connectivity(connectivity, expected):
    mask = np.eye(3, dtype=bool)
    result = components.remove_small(mask, 3, connectivity)
    np.testing.assert_array_equal(result, mask if expected else np.zeros_like(mask))


def test_keep_largest():
    mask = np.zeros((6, 8), dtype=bool)
    mask[0, 0] = True
    mask[3:5, 4:7] = True
    expected = mask.copy()
    expected[0, 0] = False
    np.testing.assert_array_equal(components.keep_largest(mask), expected)


@pytest.mark.parametrize("operation", [components.keep_largest, components.fill_holes])
@pytest.mark.parametrize("value", [False, True])
def test_helpers_on_uniform_masks(operation, value):
    mask = np.full((4, 5), value, dtype=bool)
    result = operation(mask)
    np.testing.assert_array_equal(result, mask)
    assert result.dtype == np.bool_


def test_remove_small_empty_foreground():
    mask = np.zeros((3, 4), dtype=bool)
    np.testing.assert_array_equal(components.remove_small(mask, 1), mask)


def test_fill_holes_preserves_background_connected_to_each_border():
    mask = np.ones((9, 9), dtype=bool)
    mask[0:3, 1] = False
    mask[6:9, 7] = False
    mask[4, 0:2] = False
    mask[4, 7:9] = False
    mask[3:6, 3:6] = False
    original = mask.copy()
    expected = mask.copy()
    expected[3:6, 3:6] = True
    result = components.fill_holes(mask)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(mask, original)


def test_fill_holes_uses_four_connected_background():
    mask = np.ones((3, 3), dtype=bool)
    mask[0, 0] = mask[1, 1] = False
    expected = mask.copy()
    expected[1, 1] = True
    np.testing.assert_array_equal(components.fill_holes(mask), expected)


@pytest.mark.parametrize("connectivity", [0, 1, 6, -4, 4.0, "8", None, True, np.bool_(False)])
def test_invalid_connectivity(connectivity):
    with pytest.raises(ValueError, match="connectivity must be 4 or 8"):
        components.label(np.zeros((3, 3), dtype=bool), connectivity)


def test_numpy_integer_connectivity():
    _, n = components.label(np.eye(3, dtype=bool), np.int64(8))
    assert n == 1


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1)])
def test_invalid_dimensions(shape):
    with pytest.raises(ValueError, match="2D"):
        components.label(np.zeros(shape, dtype=bool))


def test_non_bool_input():
    with pytest.raises(TypeError, match="bool dtype"):
        components.label(np.zeros((3, 3), dtype=np.float32))
