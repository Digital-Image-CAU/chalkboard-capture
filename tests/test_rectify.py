"""Tests for Stage 2 board rectification, on a synthetic board photographed at an angle."""

import argparse

import numpy as np
import pytest

from chalkboard_capture import io
from chalkboard_capture.__main__ import main, parse_corners
from chalkboard_capture.board import rectify
from chalkboard_capture.core import filters, geometry

# The flat board: 300 x 200, smooth texture (so bilinear resampling twice stays
# close) plus dark lines to check that geometry is preserved.
BW, BH = 300, 200
rng = np.random.default_rng(0)
BOARD = 0.6 + 0.3 * filters.gaussian_blur(rng.random((BH, BW), dtype=np.float32), 4.0)
BOARD[50:53, :] = 0.1          # horizontal line
BOARD[:, 150:153] = 0.1        # vertical line
# Where its corners appear in a 480 x 360 photo taken at an angle (TL, TR, BR, BL).
CORNERS = np.array([[60, 40], [420, 70], [400, 320], [80, 300]], np.float64)
RECT = np.array([[0, 0], [BW - 1, 0], [BW - 1, BH - 1], [0, BH - 1]], np.float64)
PHOTO = geometry.warp_perspective(BOARD, geometry.find_homography(RECT, CORNERS), (480, 360))
INNER = (slice(8, -8), slice(8, -8))


def test_rectify_recovers_board():
    # Corners in any order give back the flat board.
    shuffled = CORNERS[[2, 0, 3, 1]]
    out = rectify.rectify(PHOTO, shuffled, size=(BW, BH))
    assert out.shape == (BH, BW) and out.dtype == np.float32
    assert np.abs(out - BOARD)[INNER].mean() < 0.01
    # The lines are straight again, at their original rows / columns.
    assert out[51, 10:-10].max() < 0.3 and out[10:-10, 151].max() < 0.3


def test_output_size_from_corners():
    # Default size: the longer of the two opposite edges, so nothing is shrunk.
    width, height = rectify.output_size(CORNERS)
    top = np.linalg.norm(CORNERS[1] - CORNERS[0])
    left = np.linalg.norm(CORNERS[3] - CORNERS[0])
    assert width == round(top) and height == round(left)
    assert rectify.rectify(PHOTO, CORNERS).shape == (height, width)


def test_rectify_color():
    rgb = np.repeat(PHOTO[..., None], 3, axis=2)
    out = rectify.rectify(rgb, CORNERS, size=(BW, BH))
    assert out.shape == (BH, BW, 3)
    np.testing.assert_allclose(out[..., 0], rectify.rectify(PHOTO, CORNERS, size=(BW, BH)), atol=1e-6)


def test_parse_corners():
    np.testing.assert_array_equal(parse_corners("1,2,3,4,5,6,7,8"), [[1, 2], [3, 4], [5, 6], [7, 8]])
    for bad in ["1,2,3", "a,b,c,d,e,f,g,h"]:
        with pytest.raises(argparse.ArgumentTypeError):
            parse_corners(bad)


def test_cli_board_with_corners(tmp_path):
    # Hand-given corners: the written board has the rectified size.
    src, dst = tmp_path / "photo.png", tmp_path / "board.png"
    io.write_image(src, PHOTO)
    corners = ",".join(str(int(v)) for v in CORNERS.ravel())
    main(["board", str(src), "-o", str(dst), "--corners", corners])
    width, height = rectify.output_size(CORNERS)
    assert io.read_image(dst).shape[:2] == (height, width)


def chalkboard_photo(corners, size=(480, 360)):
    """A dark green chalkboard with chalk lines, seen at an angle on a light wall."""
    board = np.empty((BH, BW, 3), np.float32)
    board[:] = [0.15, 0.3, 0.2]
    for y in range(20, BH - 20, 30):
        board[y:y + 2, 20:-20] = 0.9              # lines of chalk writing
    board[30:170, 140:142] = 0.9
    H = geometry.find_homography(RECT, corners)
    width, height = size
    on_board = geometry.warp_perspective(np.ones((BH, BW), np.float32), H, size)[..., None]
    # Wall: light, with uneven lighting from left to right.
    wall = np.tile(np.linspace(0.85, 0.65, width, dtype=np.float32)[None, :, None], (height, 1, 3))
    return geometry.warp_perspective(board, H, size) + (1 - on_board) * wall


def test_detect_board_finds_corners():
    found = rectify.detect_board(chalkboard_photo(CORNERS))
    assert found is not None
    # Within 2 % of the image size of the true corners, in TL, TR, BR, BL order.
    assert np.abs(found - CORNERS).max() < 0.02 * 480


def test_detect_board_none_when_unsure():
    # A board cut by the image border (true corners outside the photo), and a photo
    # with no board at all: no guess, the caller falls back to manual corners.
    cut = np.array([[-40, 40], [520, 60], [520, 320], [-40, 300]], np.float64)
    assert rectify.detect_board(chalkboard_photo(cut)) is None
    assert rectify.detect_board(np.full((360, 480, 3), 0.8, np.float32)) is None


def test_cli_board_auto_and_fallback(tmp_path, capsys):
    # Without --corners the board is detected and rectified; when detection fails
    # the photo is enhanced as it is and the user is told how to give the corners.
    src, dst = tmp_path / "photo.png", tmp_path / "board.png"
    io.write_image(src, chalkboard_photo(CORNERS))
    main(["board", str(src), "-o", str(dst)])
    assert io.read_image(dst).shape[:2] != (360, 480)
    io.write_image(src, np.full((360, 480, 3), 0.8, np.float32))
    main(["board", str(src), "-o", str(dst)])
    assert io.read_image(dst).shape[:2] == (360, 480)
    assert "--corners" in capsys.readouterr().out
