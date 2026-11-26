"""Tests for the neural baseline. Skipped when PyTorch is not installed.

The pre/post-processing is tested with a tiny fake network, so no weights are
downloaded. The real DeepLabV3 test only runs when its weights are already cached.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chalkboard_capture.baseline.segment import PERSON_CLASS, PersonSegmenter  # noqa: E402


class FakeNet(torch.nn.Module):
    """Says "person" wherever the red channel is brighter than blue (after normalization)."""

    def __init__(self):
        super().__init__()
        self.seen_shape = None

    def forward(self, x):
        self.seen_shape = tuple(x.shape)
        scores = torch.zeros(x.shape[0], 21, x.shape[2], x.shape[3], device=x.device)
        red = x[:, 0] * 0.229 + 0.485
        blue = x[:, 2] * 0.225 + 0.406
        scores[:, PERSON_CLASS] = (red - blue) * 20.0
        return {"out": scores}


def _frame(h=60, w=80):
    """Dark blue board with a red rectangle standing in for the instructor."""
    frame = np.zeros((h, w, 3), np.float32)
    frame[..., 2] = 0.6
    frame[20:50, 30:45] = (0.9, 0.2, 0.1)
    return frame


def test_mask_shape_dtype_and_content():
    seg = PersonSegmenter(device="cpu", model=FakeNet())
    mask = seg(_frame())
    assert mask.shape == (60, 80) and mask.dtype == np.bool_
    expected = np.zeros((60, 80), bool)
    expected[20:50, 30:45] = True
    np.testing.assert_array_equal(mask, expected)


def test_large_frame_is_downscaled_then_mask_restored():
    net = FakeNet()
    seg = PersonSegmenter(device="cpu", model=net, max_side=64)
    frame = _frame(120, 160)
    frame[20:50, 30:45] = (0.0, 0.0, 0.6)
    frame[40:100, 60:90] = (0.9, 0.2, 0.1)
    mask = seg(frame)
    assert net.seen_shape == (1, 3, 48, 64)
    assert mask.shape == (120, 160)
    expected = np.zeros((120, 160), bool)
    expected[40:100, 60:90] = True
    iou = (mask & expected).sum() / (mask | expected).sum()
    assert iou > 0.85


def test_full_resolution_when_max_side_is_none():
    net = FakeNet()
    PersonSegmenter(device="cpu", model=net, max_side=None)(_frame(120, 160))
    assert net.seen_shape == (1, 3, 120, 160)


def test_dilate_adds_a_margin():
    frame = _frame()
    raw = PersonSegmenter(device="cpu", model=FakeNet())(frame)
    grown = PersonSegmenter(device="cpu", model=FakeNet(), dilate=3)(frame)
    expected = np.zeros((60, 80), bool)
    expected[17:53, 27:48] = True
    np.testing.assert_array_equal(grown, expected)
    assert (grown & raw).sum() == raw.sum()


def test_person_probability():
    prob = PersonSegmenter(device="cpu", model=FakeNet()).person_probability(_frame())
    assert prob.shape == (60, 80) and prob.dtype == np.float32
    assert prob[30, 35] > 0.99 and prob[5, 5] < 0.01


def test_empty_board_gives_empty_mask():
    frame = np.zeros((60, 80, 3), np.float32)
    frame[..., 2] = 0.6
    assert not PersonSegmenter(device="cpu", model=FakeNet())(frame).any()


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        PersonSegmenter(device="cpu", model=FakeNet(), backbone="vgg")
    with pytest.raises(ValueError):
        PersonSegmenter(device="cpu", model=FakeNet(), dilate=-1)
    with pytest.raises(ValueError):
        PersonSegmenter(device="cpu", model=FakeNet())(np.zeros((60, 80), np.float32))


def test_real_deeplabv3_finds_nobody_on_an_empty_board():
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    if not list(cache.glob("deeplabv3_mobilenet_v3_large-*.pth")):
        pytest.skip("DeepLabV3 weights not downloaded")
    frame = np.full((240, 320, 3), 0.15, np.float32)
    mask = PersonSegmenter(device="cpu", backbone="mobilenet_v3_large")(frame)
    assert mask.shape == (240, 320) and mask.mean() < 0.01
