"""Tests for Stage 2 board enhancement, on a synthetic board with known illumination.

The last test also runs on the real photos of data/boards/ when they are present.
"""

from pathlib import Path

import numpy as np
import pytest

from chalkboard_capture import io
from chalkboard_capture.board import enhance
from chalkboard_capture.core import color, filters

H, W = 120, 160
# Illumination: bright on the left, dark on the right (shadow / uneven lighting).
LIGHT = np.tile(np.linspace(1.0, 0.4, W, dtype=np.float32), (H, 1))
# Reflectance: white board (0.9) with a few 3-pixel dark strokes (0.2).
BOARD = np.full((H, W), 0.9, np.float32)
STROKES = np.zeros((H, W), bool)
STROKES[30:33, 20:140] = True       # horizontal line
STROKES[40:100, 50:53] = True       # vertical line
STROKES[60:63, 90:150] = True       # line in the dark half
BOARD[STROKES] = 0.2
WHITEBOARD = BOARD * LIGHT
INNER = (slice(10, -10), slice(10, -10))  # skip borders in comparisons


def test_is_chalkboard():
    assert not enhance.is_chalkboard(WHITEBOARD)
    assert enhance.is_chalkboard(color.invert(WHITEBOARD))


def test_is_chalkboard_bright_board():
    # A light green/gray chalkboard (0.55) is brighter than mid-gray: the decision
    # must come from the bright chalk strokes, not from the board brightness.
    board = np.full((H, W), 0.55, np.float32)
    board[STROKES] = 0.95
    assert enhance.is_chalkboard(board)


def test_is_chalkboard_accepts_rgb():
    # RGB input gives the same answer as its gray version (only sampled pixels are converted).
    for board in (WHITEBOARD, color.invert(WHITEBOARD)):
        rgb = np.repeat(board[..., None], 3, axis=2)
        assert enhance.is_chalkboard(rgb) == enhance.is_chalkboard(board)


def test_estimate_background_removes_strokes():
    # The background follows the illumination of the bare board, strokes included.
    bg = enhance.estimate_background(WHITEBOARD)
    assert bg.shape == (H, W) and bg.dtype == np.float32
    expected = 0.9 * LIGHT
    assert np.abs(bg - expected)[INNER].max() < 0.05
    # On the strokes, the estimate is the board, not the dark ink.
    assert np.abs(bg - expected)[STROKES].max() < 0.05


def test_normalize_illumination_flattens_background():
    out = enhance.normalize_illumination(WHITEBOARD)
    assert out.shape == (H, W) and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1
    background = out[INNER][~STROKES[INNER]]
    # Before: the background goes from 0.9 to 0.36. After: flat, close to 1.
    assert background.mean() > 0.95 and background.std() < 0.03
    # Strokes stay dark on both the bright and the dark side.
    assert out[STROKES].max() < 0.4


def test_adaptive_threshold_finds_strokes():
    # Works directly on the unevenly lit board: the threshold follows the local mean.
    mask = enhance.adaptive_threshold(WHITEBOARD)
    assert mask.shape == (H, W) and mask.dtype == bool
    assert mask[STROKES].mean() > 0.95          # almost every stroke pixel is found
    assert mask[~STROKES].mean() < 0.01         # almost no background pixel is marked


def test_adaptive_threshold_ignores_flat_noise():
    # Small noise on a flat board stays under the margin c: no strokes.
    rng = np.random.default_rng(0)
    flat = (0.8 + 0.005 * rng.standard_normal((H, W))).astype(np.float32)
    assert not enhance.adaptive_threshold(flat).any()


def test_enhance_board_whiteboard_rgb():
    # RGB in, gray (H, W) out: white background, dark strokes, despite the lighting.
    rgb = np.repeat(WHITEBOARD[..., None], 3, axis=2)
    out = enhance.enhance_board(rgb)
    assert out.shape == (H, W) and out.dtype == np.float32
    assert out[INNER][~STROKES[INNER]].mean() > 0.95
    assert out[STROKES].mean() < 0.1


def test_enhance_board_chalkboard_same_convention():
    # A chalkboard (bright strokes) gives the same dark-on-white result.
    chalk = enhance.enhance_board(color.invert(WHITEBOARD))
    assert chalk[INNER][~STROKES[INNER]].mean() > 0.95
    assert chalk[STROKES].mean() < 0.1
    # Forcing the wrong board type is honored: strokes come out bright.
    forced = enhance.enhance_board(color.invert(WHITEBOARD), chalkboard=False)
    assert forced[STROKES].mean() > 0.9


def test_enhance_board_binarize_removes_specks():
    # Binary output is only 0 (stroke) or 1 (board); isolated dark pixels are dropped.
    board = WHITEBOARD.copy()
    specks = [(20, 100), (80, 20), (110, 120)]
    for y, x in specks:
        board[y, x] = 0.0
    out = enhance.enhance_board(board, binarize=True)
    assert set(np.unique(out)) <= {0.0, 1.0}
    assert (out[STROKES] == 0).mean() > 0.95
    assert all(out[y, x] == 1 for y, x in specks)


def test_enhance_board_binarize_ignores_smudges():
    # An erased / smudged area: blotches a little darker than the board, a few pixels
    # wide (so the speck filter alone cannot remove them). Only real strokes are kept.
    rng = np.random.default_rng(1)
    blotches = filters.gaussian_blur(rng.standard_normal((H, W)).astype(np.float32), 1.5)
    smudge = (slice(75, 115), slice(100, 155))
    board = BOARD.copy()
    board[smudge] -= 0.25 * np.abs(blotches[smudge])
    out = enhance.enhance_board(board * LIGHT, binarize=True)
    assert (out[STROKES] == 0).mean() > 0.95
    assert (out[smudge] == 0).mean() < 0.02


def test_enhance_board_binarize_keeps_faint_strokes():
    # A stroke drawn partly with faint (colored) chalk: the faint part is not dark
    # enough for Otsu, but it is connected to the dark part, so it must be kept.
    board = BOARD.copy()
    faint = np.zeros((H, W), bool)
    faint[30:33, 80:140] = True          # right half of the horizontal line
    board[faint] = 0.65
    out = enhance.enhance_board(board * LIGHT, binarize=True)
    assert (out[faint] == 0).mean() > 0.9
    assert (out[STROKES & ~faint] == 0).mean() > 0.95


BOARDS = Path(__file__).resolve().parents[1] / "data" / "boards"
# Photos where the board fills most of the frame. Excluded on purpose: 05, 07 and 10
# (commons), where the room is larger than the board; they need rectification first.
CHALKBOARDS = ["01_faint_chalk_frontal_a.jpg", "02_faint_chalk_frontal_b.jpg",
               "03_angled_glare_crypto.jpg", "04_angled_colored_chalk.jpg",
               "06_angled_smeared_graph.jpg", "08_angled_room.jpg",
               "09_far_small_board_b.jpg", "11_multi_panel_dense.jpg",
               "12_old_board_frontal.jpg", "13_green_wide_faint.jpg",
               "14_green_closeup_angled.jpg", "15_closeup_clean.jpg",
               "16_lecture_hall_wide.jpg", "17_framed_frontal.jpg"]
WHITEBOARDS = [f"{i:02d}_board_t{t:03d}s.png" for i, t in
               zip(range(1, 13), [1, 31, 116, 146, 257, 314, 334, 370, 416, 488, 518, 555])]


@pytest.mark.skipif(not BOARDS.is_dir(), reason="data/boards/ not downloaded (see data/README.md)")
@pytest.mark.parametrize("name, expected",
                         [(n, True) for n in CHALKBOARDS] + [(n, False) for n in WHITEBOARDS])
def test_is_chalkboard_real_photos(name, expected):
    path = BOARDS / name
    if not path.exists():
        pytest.skip(f"{name} not downloaded")
    gray = color.rgb_to_gray(io.read_image(path))
    assert enhance.is_chalkboard(gray) == expected
