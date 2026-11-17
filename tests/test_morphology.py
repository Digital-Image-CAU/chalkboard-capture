"""Morphology contracts, including borders omitted by the shared core test."""

import cv2
import numpy as np
import pytest

from chalkboard_capture.core import morphology


@pytest.mark.parametrize("operation", ["erode", "dilate"])
@pytest.mark.parametrize("dtype", [np.bool_, np.float32])
@pytest.mark.parametrize("shape,size", [((7, 9), 3), ((2, 3), 5), ((1, 5), 3), ((5, 1), 3)])
def test_matches_reference_including_borders(operation, dtype, shape, size):
    values = np.random.default_rng(42).random(shape, dtype=np.float32)
    img = values > 0.5 if dtype == np.bool_ else values
    original = img.copy()
    reference_input = img.astype(np.uint8) if dtype == np.bool_ else img
    expected = getattr(cv2, operation)(
        reference_input, np.ones((size, size), np.uint8), borderType=cv2.BORDER_REPLICATE
    ).astype(dtype)

    result = getattr(morphology, operation)(img, size)

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(img, original)
    assert result.shape == img.shape
    assert result.dtype == img.dtype
    assert not np.shares_memory(result, img)


def test_edge_replication():
    img = np.array([[0.2, 0.8, 0.4]], dtype=np.float32)
    np.testing.assert_array_equal(
        morphology.erode(img), np.array([[0.2, 0.2, 0.4]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        morphology.dilate(img), np.array([[0.8, 0.8, 0.8]], dtype=np.float32)
    )


@pytest.mark.parametrize("operation", [morphology.erode, morphology.dilate])
@pytest.mark.parametrize("dtype", [np.bool_, np.float32])
def test_size_one_returns_independent_copy(operation, dtype):
    img = np.array([[0, 1], [1, 0]], dtype=dtype)
    result = operation(img, 1)
    np.testing.assert_array_equal(result, img)
    assert result.dtype == img.dtype
    assert not np.shares_memory(result, img)


@pytest.mark.parametrize("operation", [
    morphology.erode, morphology.dilate, morphology.opening, morphology.closing
])
@pytest.mark.parametrize("value", [False, True])
def test_constant_bool_mask(operation, value):
    img = np.full((4, 6), value, dtype=bool)
    result = operation(img, 5)
    np.testing.assert_array_equal(result, img)
    assert result.dtype == np.bool_


@pytest.mark.parametrize("dtype", [np.bool_, np.float32])
def test_opening_removes_isolated_pixel(dtype):
    expected = np.zeros((11, 11), dtype=dtype)
    expected[4:9, 4:9] = 1
    img = expected.copy()
    img[1, 1] = 1
    result = morphology.opening(img)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == img.dtype


@pytest.mark.parametrize("dtype", [np.bool_, np.float32])
def test_closing_fills_small_hole(dtype):
    expected = np.zeros((11, 11), dtype=dtype)
    expected[3:8, 3:8] = 1
    img = expected.copy()
    img[5, 5] = 0
    result = morphology.closing(img)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == img.dtype


@pytest.mark.parametrize("operation", [morphology.erode, morphology.dilate])
@pytest.mark.parametrize("size", [0, -1, 2, 4, 3.0, "3", None, True, np.bool_(True)])
def test_invalid_kernel_size(operation, size):
    with pytest.raises(ValueError, match="positive odd integer"):
        operation(np.zeros((3, 3), dtype=bool), size)


def test_numpy_integer_size_and_noncontiguous_input():
    img = np.arange(30, dtype=np.float32).reshape(5, 6)[:, ::2]
    result = morphology.dilate(img, np.int64(3))
    expected = cv2.dilate(img, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("operation", [morphology.erode, morphology.dilate])
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (3,), (3, 3, 3)])
def test_invalid_image_shape(operation, shape):
    with pytest.raises(ValueError, match="non-empty 2D array"):
        operation(np.zeros(shape, dtype=np.float32))
