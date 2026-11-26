"""Tests for the evaluation script, on small synthetic videos (no file, no network)."""

import numpy as np
import pytest

from chalkboard_capture.eval import evaluate, metrics

H, W = 48, 64


def _board():
    """Dark board with two chalk strokes."""
    board = np.full((H, W, 3), 0.15, np.float32)
    board[10:12, 5:60] = 0.9
    board[30:32, 5:60] = 0.9
    return board


def _person_box(k):
    """The fake instructor: a box moving 4 pixels to the right at every frame."""
    return slice(8, 44), slice(4 + 4 * k, 16 + 4 * k)


def _video(n=10):
    """(frames, ground-truth masks) of an instructor walking in front of the board."""
    frames, masks = [], {}
    for k in range(n):
        frame = _board()
        mask = np.zeros((H, W), bool)
        mask[_person_box(k)] = True
        frame[mask] = (0.8, 0.5, 0.4)
        frames.append((k * 5, frame))
        masks[k * 5] = mask
    return frames, masks


def _is_person(frame):
    """Exact detector of the fake instructor (red but not white like the chalk)."""
    return (frame[..., 0] > 0.7) & (frame[..., 1] < 0.7)


class CopyAccumulator:
    """Minimal accumulator with the BoardAccumulator interface, for the tests."""

    def __init__(self):
        self.board = None
        self.known = None

    def update(self, frame, mask):
        if self.board is None:
            self.board = np.zeros_like(frame)
            self.known = np.zeros(mask.shape, bool)
        self.board[~mask] = frame[~mask]
        self.known |= ~mask


def test_mask_scores():
    truth = np.zeros((10, 10), bool)
    truth[:, :4] = True
    pred = np.zeros((10, 10), bool)
    pred[:, 2:6] = True
    s = metrics.mask_scores(pred, truth)
    assert s["iou"] == pytest.approx(20 / 60)
    assert s["precision"] == pytest.approx(0.5) and s["recall"] == pytest.approx(0.5)
    assert s["f1"] == pytest.approx(0.5)
    assert metrics.mask_scores(truth, truth) == {"iou": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    empty = np.zeros((10, 10), bool)
    assert metrics.mask_scores(empty, empty)["iou"] == 1.0
    assert metrics.mask_scores(empty, truth)["recall"] == 0.0
    assert metrics.mask_scores(truth, empty)["precision"] == 0.0


def test_psnr_region():
    ref = np.zeros((10, 10), np.float32)
    img = ref.copy()
    img[:, 5:] = 0.1
    left = np.zeros((10, 10), bool)
    left[:, :5] = True
    assert metrics.psnr(img, ref, left) == float("inf")
    assert metrics.psnr(img, ref, ~left) == pytest.approx(20.0, abs=1e-4)
    assert np.isnan(metrics.psnr(img, ref, np.zeros((10, 10), bool)))  # no pixel: no score


def test_read_changes(tmp_path):
    path = tmp_path / "truth.txt"
    path.write_text("# slide changes\n300\n120  # second slide\n\n")
    assert evaluate.read_changes(path) == [120, 300]


def test_evaluate_masks_against_ground_truth():
    frames, truth = _video()

    def perfect(frame):
        return _is_person(frame)

    def too_small(frame):
        mask = perfect(frame)
        mask[:, ::2] = False
        return mask

    def unfinished(frame):
        raise NotImplementedError

    results = evaluate.evaluate_masks(
        frames, {"perfect": perfect, "small": too_small, "todo": unfinished}, truth.get
    )
    assert results["todo"] == {"error": "not implemented yet"}
    assert results["perfect"]["scored"] == 10
    assert results["perfect"]["iou"] == pytest.approx(1.0)
    assert results["small"]["precision"] == pytest.approx(1.0)
    assert results["small"]["recall"] == pytest.approx(0.5)
    assert results["small"]["area"] == pytest.approx(results["perfect"]["area"] / 2)
    assert results["perfect"]["ms_per_frame"] >= 0


def test_evaluate_masks_against_another_method_and_warmup():
    frames, truth = _video()
    calls = {"n": 0}

    def warming_up(frame):
        calls["n"] += 1
        if calls["n"] <= 3:
            return np.ones(frame.shape[:2], bool)
        return _is_person(frame)

    results = evaluate.evaluate_masks(
        frames, {"ours": warming_up, "baseline": _is_person}, "baseline"
    )
    assert results["ours"]["warmup"] == 3 and results["ours"]["scored"] == 7
    assert results["ours"]["iou"] == pytest.approx(1.0)
    assert results["baseline"]["scored"] == 0 and results["baseline"]["iou"] is None
    with pytest.raises(ValueError):
        evaluate.evaluate_masks(frames, {"ours": warming_up}, "baseline")


def test_reference_warmup_is_not_used_as_truth():
    frames, truth = _video()
    calls = {"n": 0}

    def warming_up(frame):
        calls["n"] += 1
        if calls["n"] <= 3:
            return np.ones(frame.shape[:2], bool)
        return _is_person(frame)

    results = evaluate.evaluate_masks(frames, {"other": _is_person, "rolling": warming_up}, "rolling")
    # The three all-True reference masks are not a truth: without the fix `other` would be
    # scored on 10 frames, three of them against a mask that is True everywhere.
    assert results["other"]["scored"] == 7
    assert results["other"]["iou"] == pytest.approx(1.0)
    assert results["rolling"]["warmup"] == 3


def test_reference_always_warming_up_gives_no_score():
    frames, _ = _video(4)
    results = evaluate.evaluate_masks(
        frames, {"other": _is_person, "ref": lambda f: np.ones(f.shape[:2], bool)}, "ref"
    )
    assert results["other"]["scored"] == 0 and results["other"]["iou"] is None


def test_evaluate_reconstruction():
    frames, truth = _video()
    by_frame = {id(f): truth[i] for i, f in frames}
    fns = {
        "perfect": lambda f: by_frame[id(f)],
        "no mask": lambda f: np.zeros(f.shape[:2], bool),
    }
    results = evaluate.evaluate_reconstruction(frames, fns, _board(), accumulator=CopyAccumulator)
    assert results["perfect"]["recovered"] == pytest.approx(1.0)
    assert results["perfect"]["psnr"] == float("inf")
    assert results["perfect"]["ssim"] == pytest.approx(1.0)
    # Without a mask the board is just the last frame, instructor included.
    assert results["no mask"]["psnr"] == pytest.approx(results["last frame"]["psnr"])
    assert results["no mask"]["ssim"] < 0.99
    assert results["last frame"]["frames"] == 10


def test_evaluate_reconstruction_partial_recovery_and_region():
    frames, truth = _video(3)  # the instructor never leaves columns 12-16
    by_frame = {id(f): truth[i] for i, f in frames}
    region = np.zeros((H, W), bool)
    region[:, :32] = True
    results = evaluate.evaluate_reconstruction(
        frames, {"perfect": lambda f: by_frame[id(f)]}, _board(), region, CopyAccumulator
    )
    hidden = 36 * 4  # rows 8-44, columns 12-16 are hidden in the three frames
    assert results["perfect"]["recovered"] == pytest.approx(1 - hidden / region.sum())
    assert results["perfect"]["psnr"] == float("inf")  # what was recovered is exact


def test_evaluate_reconstruction_reports_missing_accumulator():
    frames, _ = _video(2)
    results = evaluate.evaluate_reconstruction(
        frames, {"m": lambda f: np.zeros(f.shape[:2], bool)}, _board()
    )
    # Real BoardAccumulator: skipped by conftest while it is a stub, checked once it exists.
    assert results["m"].get("error") == "not implemented yet" or results["m"]["recovered"] == 1.0


def test_evaluate_slides():
    slide_a = np.full((H, W, 3), 0.2, np.float32)
    slide_a[5:20, 5:30] = 0.9
    slide_b = np.full((H, W, 3), 0.8, np.float32)
    slide_b[25:40, 30:60] = 0.1
    frames = [(i * 5, slide_a if i < 20 else slide_b) for i in range(40)]
    result = evaluate.evaluate_slides(frames, truth=[100], tolerance=5)
    assert result["detected"] == [100]
    assert result["precision"] == 1.0 and result["recall"] == 1.0


def test_truth_masks_and_cli(tmp_path, capsys):
    from chalkboard_capture import io

    frames, truth = _video(6)
    video = tmp_path / "walk.mp4"
    io.write_video(video, [np.kron(f, np.ones((4, 4, 1), np.float32)) for _, f in frames], fps=10)
    for i in range(6):
        io.write_image(tmp_path / "gt" / f"mask_{i:04d}.png", np.kron(truth[i * 5], np.ones((4, 4))).astype(np.float32))
    read = evaluate.truth_masks(tmp_path / "gt")
    assert read(2).shape == (H * 4, W * 4) and read(2).dtype == np.bool_ and read(99) is None

    out = tmp_path / "result.json"
    evaluate.main(["--json", str(out), "masks", str(video), "--truth", str(tmp_path / "gt"), "--step", "1", "--methods", "rolling"])
    printed = capsys.readouterr().out
    assert "rolling" in printed and out.exists()


def test_region_is_checked():
    assert evaluate._region(None, (H, W)) is None
    assert evaluate._region("4,2,10,8", (H, W)).sum() == 6 * 6
    for bad in ("10,2,4,8", "4,8,10,2", "4,2,4,8", "0,0,999,8", "-1,0,5,5", "1,2,3", "a,b,c,d"):
        with pytest.raises(ValueError):
            evaluate._region(bad, (H, W))


def test_json_safe():
    import json

    row = {"psnr": float("inf"), "ssim": float("nan"), "n": 3, "rows": [np.float32(0.5), -float("inf")]}
    safe = evaluate.json_safe(row)
    assert safe == {"psnr": "inf", "ssim": None, "n": 3, "rows": [0.5, "-inf"]}
    json.dumps(safe, allow_nan=False)  # valid JSON


def test_one_failing_method_does_not_stop_the_others(monkeypatch):
    import argparse

    def make(method, *args):
        if method == "baseline":
            raise OSError("cannot download the weights")
        if method == "offline":
            raise ValueError("require 0 <= start < stop <= frame_count")
        return _is_person

    monkeypatch.setattr(evaluate, "make_mask_fn", make)
    args = argparse.Namespace(methods=["rolling", "offline", "baseline"], video="x.mp4", step=5, start=0, stop=None)
    fns, unavailable = evaluate._mask_fns(args)
    assert list(fns) == ["rolling"]
    assert "cannot download" in unavailable["baseline"]["error"]
    assert "frame_count" in unavailable["offline"]["error"]


def test_cli_writes_valid_json_and_rejects_a_bad_region(tmp_path):
    import json

    from chalkboard_capture import io

    frames, _ = _video(4)
    video = tmp_path / "walk.mp4"
    io.write_video(video, [f for _, f in frames], fps=10)
    io.write_image(tmp_path / "ref.png", _board())
    out = tmp_path / "result.json"
    evaluate.main(["--json", str(out), "video", str(video), str(tmp_path / "ref.png"), "--step", "1", "--methods", "rolling"])
    json.loads(out.read_text(), parse_constant=lambda name: pytest.fail(f"{name} in the JSON file"))
    with pytest.raises(SystemExit):
        evaluate.main(["video", str(video), str(tmp_path / "ref.png"), "--region", "30,0,10,20"])
