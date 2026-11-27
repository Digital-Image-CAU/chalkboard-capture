import numpy as np
import pytest

from chalkboard_capture import io
from chalkboard_capture.video.pipeline import offline_mask, processing_size


def _video(path, n=30, shape=(48, 64)):
    frames = []
    for k in range(n):
        img = np.full(shape + (3,), 0.3, np.float32)
        img[:, :, 0] = k / n  # the red channel encodes the frame index
        frames.append(img)
    io.write_video(path, frames, fps=10)
    return frames


def test_grid_reader_reads_in_order_and_reduces(tmp_path):
    video = tmp_path / "v.mp4"
    _video(video)
    reader = io.GridReader(video, step=3, size=(32, 24), keep=4)
    index, frame = reader(6)
    assert index == 6 and frame.shape == (24, 32, 3) and frame.dtype == np.float32
    assert abs(float(frame[..., 0].mean()) - 6 / 30) < 0.03
    # Earlier frames of the window are still there, later ones are decoded on demand.
    assert reader(3)[0] == 3
    assert abs(float(reader(27)[1][..., 0].mean()) - 27 / 30) < 0.03
    with pytest.raises(ValueError):
        reader(3)  # out of the window of 4 frames now
    with pytest.raises(ValueError):
        reader(4)  # not on the grid
    # Past the real end: the last frame, with the requested index.
    index, frame = reader(300)
    assert index == 300 and abs(float(frame[..., 0].mean()) - 27 / 30) < 0.03
    reader.close()


def test_processing_size():
    assert processing_size(1920, 1080) == (640, 360)
    assert processing_size(1280, 960) == (640, 480)
    assert processing_size(320, 240) == (320, 240)


def test_offline_mask_returns_full_size_masks(tmp_path):
    video = tmp_path / "v.mp4"
    frames = _video(video, n=20, shape=(90, 160))
    size = processing_size(160, 90)
    reader = io.GridReader(video, step=2, size=size)
    mask_fn = offline_mask(reader, fps=10, frame_count=20, step=2, size=size)
    for _, frame in io.iter_frames(video, step=2):
        mask = mask_fn(frame)
        assert mask.shape == frame.shape[:2] and mask.dtype == bool
    with pytest.raises(RuntimeError):
        mask_fn(frames[0])  # more frames than the video has
