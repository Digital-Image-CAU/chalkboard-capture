import numpy as np
import pytest

from chalkboard_capture.video.accumulate import BoardAccumulator


def test_last_visible_observation_overwrites_writing_and_erasure():
    # The same decoder buffer is reused for every observation.
    frame = np.zeros((2, 3, 3), np.float32)
    mask = np.ones((2, 3), bool)
    acc = BoardAccumulator()
    assert acc.recovered_ratio == 0 and acc.board is None and acc.known is None
    frame[:] = 1
    assert acc.update(frame, mask) is None
    assert not acc.known.any() and not acc.board.any()
    mask[0] = False
    frame[0] = [.8, .6, .4]
    acc.update(frame, mask)
    board, known = acc.board, acc.known
    snapshot, seen = board.copy(), known.copy()
    assert board.dtype == np.float32 and board.shape == frame.shape
    assert known.dtype == bool and acc.recovered_ratio == .5
    np.testing.assert_array_equal(board[0], frame[0])
    assert not board[1].any()
    frame[:] = .25
    mask[:] = ~mask
    acc.update(frame, mask)
    assert acc.board is board and acc.known is known
    np.testing.assert_array_equal(board[0], snapshot[0])
    assert np.all(board[1] == .25) and acc.recovered_ratio == 1
    frame[:] = 0
    mask[:] = False
    acc.update(frame, mask)
    assert not board.any()
    assert snapshot[0].all() and seen[0].all() and not seen[1].any()


def test_input_ownership_reset_and_determinism():
    rng = np.random.default_rng(123)
    frames = rng.random((4, 6, 8, 3), dtype=np.float32)[:, ::2, ::2]
    masks = rng.random(frames.shape[:-1]) < .5
    frames.flags.writeable = masks.flags.writeable = False
    acc = BoardAccumulator()
    for _ in range(2):
        acc.reset()
        assert acc.board is None and acc.known is None
        for frame, mask in zip(frames, masks):
            acc.update(frame, mask)
        expected = np.zeros_like(frames[0])
        for y, x in np.ndindex(masks.shape[1:]):
            times = np.flatnonzero(~masks[:, y, x])
            if times.size:
                expected[y, x] = frames[times[-1], y, x]
        np.testing.assert_array_equal(acc.board, expected)
        np.testing.assert_array_equal(acc.known, (~masks).any(axis=0))
        assert not np.shares_memory(acc.board, frames)
    acc.reset()
    acc.update(np.ones((1, 1, 3), np.float32), np.ones((1, 1), bool))
    assert acc.recovered_ratio == 0


@pytest.mark.parametrize("shape,dtype,mask_shape,mask_dtype,value,error", [
    ((2, 2), np.float32, (2, 2), bool, 0, ValueError),
    ((0, 2, 3), np.float32, (0, 2), bool, 0, ValueError),
    ((2, 2, 1), np.float32, (2, 2), bool, 0, ValueError),
    ((2, 2, 3), np.uint8, (2, 2), bool, 0, TypeError),
    ((2, 2, 3), np.float32, (2, 2), np.uint8, 0, TypeError),
    ((2, 2, 3), np.float32, (2, 1), bool, 0, ValueError),
    ((2, 2, 3), np.float32, (2, 2), bool, np.nan, ValueError),
    ((2, 2, 3), np.float32, (2, 2), bool, 1.1, ValueError),
    ((3, 2, 3), np.float32, (3, 2), bool, 0, ValueError),
])
def test_bad_update_does_not_change_state(shape, dtype, mask_shape, mask_dtype, value, error):
    acc = BoardAccumulator()
    acc.update(np.ones((2, 2, 3), np.float32), np.zeros((2, 2), bool))
    with pytest.raises(error):
        acc.update(np.full(shape, value, dtype), np.ones(mask_shape, mask_dtype))
    assert acc.board.shape == (2, 2, 3) and np.all(acc.board == 1)
    assert acc.known.all()
