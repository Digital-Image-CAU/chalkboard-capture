"""Tests for Stage 2 board enhancement, on a synthetic board with known illumination."""

import numpy as np

from chalkboard_capture.board import enhance
from chalkboard_capture.core import color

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
