import numpy as np
import pytest

from chalkboard_capture import io
from chalkboard_capture.video import pipeline
from chalkboard_capture.video.accumulate import BoardAccumulator
from chalkboard_capture.video.keyframes import (
    content_change,
    ink_map,
    select_keyframes,
    select_keyframes_known,
)

H, W = 180, 320
DARK, CHALK = 0.2, 0.85


def board(lines: int, start: int = 0, background: float = DARK, ink: float = CHALK) -> np.ndarray:
    """A board with horizontal strokes number start .. lines-1 (2 px thick, 12 px apart)."""
    img = np.full((H, W, 3), background, np.float32)
    for k in range(start, lines):
        y = 10 + 12 * k
        img[y:y + 2, 20:300] = ink
    return img


def test_content_change():
    empty, two, four = board(0), board(2), board(4)
    assert content_change(two, two) == 0.0
    assert content_change(empty, two) > 0
    assert content_change(two, four) > 0
    # Twice as much new writing is roughly twice the change.
    assert content_change(empty, four) == pytest.approx(2 * content_change(empty, two), rel=0.1)
    with pytest.raises(ValueError):
        content_change(two, two[:-1])


def test_ink_is_polarity_free_and_ignores_unknown_edges():
    chalk = ink_map(board(3))
    marker = ink_map(board(3, background=0.95, ink=0.1))
    # Same strokes found (the contrast differs a little, so the halos do too).
    assert chalk.any() and (chalk & marker).sum() / (chalk | marker).sum() > 0.9
    # An empty board half unknown (zeros): the edge of the unknown area is not ink.
    img = board(0)
    known = np.ones((H, W), bool)
    img[:, W // 2:] = 0
    known[:, W // 2:] = False
    assert ink_map(img).any()             # without `known`, the edge looks like a stroke
    assert not ink_map(img, known).any()  # with it, nothing


def test_writing_then_erasing_gives_the_full_board_and_the_final_board():
    # Write 1..10 lines, erase lines 0-7 gradually (one per step), write 2 new ones.
    states = [board(n) for n in range(1, 11)]
    states += [board(10, start=k) for k in range(1, 9)]
    states += [board(10, start=8) + 0, board(10, start=8)]
    final = board(10, start=8)
    final[10 + 12 * 12:10 + 12 * 12 + 2, 20:300] = CHALK
    states.append(final)
    keyframes = select_keyframes(enumerate(states))
    assert [i for i, _ in keyframes] == [9, len(states) - 1]
    np.testing.assert_array_equal(keyframes[0][1], board(10))
    np.testing.assert_array_equal(keyframes[1][1], final)


def test_same_board_is_not_repeated_and_none_is_skipped():
    states = [(0, None), (1, board(5)), (2, board(5)), (3, board(5))]
    keyframes = select_keyframes(states)
    assert len(keyframes) == 1
    assert select_keyframes([]) == []
    assert select_keyframes([(0, board(0))]) == []  # nothing written: no slide


def test_board_filling_up_as_the_instructor_moves_is_not_a_keyframe():
    # The full board becomes known column by column: one keyframe at the end.
    full = board(8)
    states = []
    for x in range(40, W + 1, 40):
        known = np.zeros((H, W), bool)
        known[:, :x] = True
        states.append((x, np.where(known[..., None], full, 0).astype(np.float32), known))
    keyframes = select_keyframes_known(states)
    assert [i for i, _, _ in keyframes] == [W]


def test_returned_boards_are_copies():
    acc_board = board(3)
    keyframes = select_keyframes([(0, acc_board)])
    acc_board[:] = 0  # the accumulator updates its board in place
    assert keyframes[0][1].any()


def test_bad_threshold():
    with pytest.raises(ValueError):
        select_keyframes([], threshold=2)


# --------------------------------------------------------------------------- pipeline


def test_split_scenes_and_cut():
    a, b = board(3), np.full((H, W, 3), 0.9, np.float32)
    frames = [(0, a), (1, a), (2, b), (3, b), (4, a)]
    scenes = [[i for i, _ in scene] for scene in pipeline.split_scenes(frames)]
    assert scenes == [[0, 1], [2, 3], [4]]
    # A scene that is not read completely is skipped, not mixed with the next one.
    it = pipeline.split_scenes(frames)
    next(it)
    assert [i for i, _ in next(it)] == [2, 3]
    # A person in front of a part of the board is not a cut.
    person = a.copy()
    person[:, 100:180] = 0.5
    assert not pipeline.is_cut(pipeline._thumb(a), pipeline._thumb(person))


def test_fill_unknown():
    img = board(2)
    known = np.ones((H, W), bool)
    known[:, :50] = False
    img[~known] = 0
    filled = pipeline.fill_unknown(img, known)
    assert np.allclose(filled[:, :50], DARK)
    assert pipeline.fill_unknown(img, None) is img


def test_process_video_resets_at_a_cut():
    no_person = lambda frame: np.zeros(frame.shape[:2], bool)  # noqa: E731
    other = board(4, background=0.9, ink=0.1)                   # another board after a cut
    frames = [(0, board(2)), (1, board(5)), (2, other), (3, other)]
    slides = pipeline.process_video(frames, mask_fn=no_person, enhance=False)
    assert [i for i, _ in slides] == [1, 3]
    np.testing.assert_array_equal(slides[1][1], other)  # nothing left from the first scene


def test_process_video_keeps_what_is_behind_the_instructor():
    # The instructor covers the left part of the board in every other frame.
    frames, masks = [], []
    for k in range(6):
        frame = board(6).copy()
        mask = np.zeros((H, W), bool)
        if k % 2 == 0:
            mask[:, :120] = True
            frame[:, :120] = 0.5
        frames.append((k, frame))
        masks.append(mask)
    calls = iter(masks)
    slides = pipeline.process_video(frames, mask_fn=lambda f: next(calls), enhance=False)
    assert len(slides) == 1
    np.testing.assert_array_equal(slides[0][1], board(6))


def test_cli_video(tmp_path):
    from chalkboard_capture.__main__ import main

    frames = [board(min(k // 3 + 1, 6)) for k in range(30)]
    video = tmp_path / "lecture.mp4"
    io.write_video(video, frames, fps=10)
    main(["video", str(video), "-o", str(tmp_path / "out"), "--step", "1", "--mask", "offline"])
    assert (tmp_path / "out" / "slides.pdf").exists()
    assert list((tmp_path / "out").glob("slide_*.png"))


def test_accumulator_states_feed_keyframes():
    acc = BoardAccumulator()
    frames = [(k, board(k + 1)) for k in range(4)]
    no_person = lambda frame: np.zeros(frame.shape[:2], bool)  # noqa: E731
    keyframes = select_keyframes(pipeline.board_states(frames, no_person, acc))
    assert [i for i, _ in keyframes] == [3]


def test_a_ghost_that_goes_away_is_not_an_erasure():
    # The mask missed a still instructor: a big textured blob sits on the board for a
    # few states, then leaves. With min_age, only the final clean board comes out.
    clean = board(5)
    ghost = clean.copy()
    ghost[80:170, 120:220] = 0.6
    ghost[80:170:6, 120:220] = 0.95  # striped shirt: lots of "ink"
    states = [(0, clean), (10, ghost), (20, ghost), (30, ghost), (40, clean), (50, clean)]
    assert [i for i, _ in select_keyframes(states, min_age=100)] == [50]
    # Without it, the blob leaving looks like an erasure.
    assert len(select_keyframes(states, min_age=0)) == 2


def test_partial_erasure_at_the_end_gives_both_boards():
    # 10 lines written long ago; at the end one is erased (10 %) and one is added.
    full = board(10)
    final = board(10, start=1)
    final[10 + 12 * 12:10 + 12 * 12 + 2, 20:300] = CHALK
    states = [(i * 10, full) for i in range(5)] + [(50, final)]
    keyframes = select_keyframes(states)
    assert [i for i, _ in keyframes] == [40, 50]
    np.testing.assert_array_equal(keyframes[1][1], final)


def test_min_age_must_be_positive():
    with pytest.raises(ValueError):
        select_keyframes([], min_age=-1)


def test_writing_over_a_partial_erasure_keeps_the_board_from_before_it():
    # 12 lines; 2 are erased (17 %: less than ERASED), then other writing goes over
    # most of the same place, so little of the old ink is still missing at the end.
    full = board(12)
    erased = board(12, start=2)
    rewritten = erased.copy()
    for k in (0, 1):
        rewritten[10 + 12 * k:12 + 12 * k, 20:250] = CHALK
    states = [(i * 10, full) for i in range(5)] + [(50, erased), (60, erased), (70, rewritten), (80, rewritten)]
    keyframes = select_keyframes(states)
    assert [i for i, _ in keyframes] == [40, 80]
    np.testing.assert_array_equal(keyframes[0][1], full)
