"""Synthetic mask evaluation: metric rules, aggregation, error classes and an end-to-end run.

The evaluation code lives in experiments/jiwon/ (never imported by the package). The end-to-end
test generates a tiny synthetic data set in a temporary folder; no real data is needed.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "jiwon"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import evaluate_synthetic_masks as ev  # noqa: E402
import synthetic_lecture as sl  # noqa: E402
import synthetic_mask_metrics as mm  # noqa: E402


def mask(shape, *boxes):
    out = np.zeros(shape, bool)
    for y0, y1, x0, x1 in boxes:
        out[y0:y1, x0:x1] = True
    return out


def row(tp, fp, fn, tn):
    counts = dict(tp=tp, fp=fp, fn=fn, tn=tn)
    return {**counts, **mm.metrics_from_counts(counts), "gt_area": tp + fn, "pred_area": tp + fp}


def test_confusion_counts_and_input_validation():
    gt = mask((10, 10), (0, 5, 0, 5))
    pred = mask((10, 10), (0, 5, 2, 7))
    assert mm.confusion(gt, pred) == {"tp": 15, "fp": 10, "fn": 10, "tn": 65}
    with pytest.raises(ValueError):
        mm.confusion(gt, pred[:9])
    with pytest.raises(TypeError):
        mm.confusion(gt.astype(np.uint8), pred)


def test_metric_formulas():
    m = mm.metrics_from_counts(dict(tp=15, fp=10, fn=10, tn=65))
    assert m["iou"] == pytest.approx(15 / 35)
    assert m["precision"] == pytest.approx(15 / 25)
    assert m["recall"] == pytest.approx(15 / 25)
    assert m["f1"] == pytest.approx(30 / 50)
    assert m["fpr"] == pytest.approx(10 / 75)
    assert m["fnr"] == pytest.approx(10 / 25)
    assert m["recall"] + m["fnr"] == pytest.approx(1.0)


def test_empty_ground_truth_rules():
    both_empty = mm.metrics_from_counts(dict(tp=0, fp=0, fn=0, tn=100))
    assert both_empty["iou"] == 1.0 and both_empty["f1"] == 1.0 and both_empty["fpr"] == 0.0
    assert all(math.isnan(both_empty[k]) for k in ("precision", "recall", "fnr"))

    false_alarm = mm.metrics_from_counts(dict(tp=0, fp=10, fn=0, tn=90))
    assert false_alarm["iou"] == 0.0 and false_alarm["f1"] == 0.0 and false_alarm["precision"] == 0.0
    assert false_alarm["fpr"] == pytest.approx(0.1)
    assert math.isnan(false_alarm["recall"]) and math.isnan(false_alarm["fnr"])

    missed = mm.metrics_from_counts(dict(tp=0, fp=0, fn=10, tn=90))
    assert missed["iou"] == 0.0 and missed["recall"] == 0.0 and missed["fnr"] == 1.0
    assert math.isnan(missed["precision"])


def test_pooled_and_frame_mean_aggregation_differ():
    rows = [row(100, 0, 0, 900), row(0, 0, 10, 990), row(0, 0, 0, 1000)]  # big hit, small miss, empty frame
    agg = mm.aggregate(rows)
    assert agg["n_frames"] == 3 and agg["n_gt_nonempty"] == 2 and agg["n_gt_empty"] == 1
    assert agg["pooled"]["recall"] == pytest.approx(100 / 110)
    assert agg["frame_mean_gt_nonempty"]["recall"] == pytest.approx(0.5)
    assert agg["frame_mean_gt_nonempty"]["iou"] == pytest.approx(0.5)
    assert agg["frame_mean_all"]["iou"] == pytest.approx((1 + 0 + 1) / 3)
    assert agg["precision_defined_frames"] == 1  # the missed frame has no predicted pixel
    assert agg["frame_mean_gt_nonempty"]["precision"] == pytest.approx(1.0)
    assert agg["empty_gt"] == {"frames": 1, "frames_with_prediction": 0, "mean_predicted_area_ratio": 0.0}
    per_scenario = {"a": mm.aggregate([row(10, 0, 0, 90)]), "b": mm.aggregate([row(0, 0, 10, 90)])}
    assert mm.scenario_mean(per_scenario)["iou"] == pytest.approx(0.5)


def classify(gt, pred, **kw):
    shape = gt.shape
    options = dict(contrast_diff=np.ones(shape, np.float32), sample_gt_fraction=np.zeros(shape, np.float32),
                   previous_gt=None, edit_zone=None, band=3)
    options.update(kw)
    return mm.classify_errors(gt, pred, **options)


def test_error_classes_partition_random_masks():
    rng = np.random.default_rng(0)
    for _ in range(5):
        gt = rng.random((40, 50)) > 0.7
        pred = rng.random((40, 50)) > 0.7
        out = classify(gt, pred, contrast_diff=rng.random((40, 50)).astype(np.float32),
                       sample_gt_fraction=rng.random((40, 50)).astype(np.float32),
                       previous_gt=rng.random((40, 50)) > 0.5, edit_zone=rng.random((40, 50)) > 0.5)
        counts = mm.confusion(gt, pred)
        assert sum(out[k] for k in mm.FN_CLASSES) == counts["fn"]
        assert sum(out[k] for k in mm.FP_CLASSES) == counts["fp"]


def test_error_class_assignment():
    shape = (60, 80)
    gt = mask(shape, (10, 40, 10, 40))
    # FN: the whole GT is missed. The boundary band is 3 px; the rest is interior.
    out = classify(gt, np.zeros(shape, bool))
    assert out["fn_boundary"] + out["fn_other"] == gt.sum() and out["fn_boundary"] > 0
    below = classify(gt, np.zeros(shape, bool), contrast_diff=np.full(shape, 0.05, np.float32))
    assert below["fn_below_threshold"] > 0 and below["fn_other"] == 0
    absorbed = classify(gt, np.zeros(shape, bool), sample_gt_fraction=np.ones(shape, np.float32))
    assert absorbed["fn_absorbed"] > 0 and absorbed["fn_other"] == 0

    # FP: a far blob is classified by priority edit > ghost > trail > other.
    blob = mask(shape, (50, 58, 60, 70))
    assert classify(gt, blob)["fp_other"] == blob.sum()
    assert classify(gt, blob, previous_gt=blob)["fp_trail"] == blob.sum()
    assert classify(gt, blob, previous_gt=blob, sample_gt_fraction=np.ones(shape, np.float32))["fp_ghost"] == blob.sum()
    assert classify(gt, blob, previous_gt=blob, sample_gt_fraction=np.ones(shape, np.float32),
                    edit_zone=np.ones(shape, bool))["fp_edit"] == blob.sum()
    ring = mask(shape, (8, 42, 8, 42)) & ~mask(shape, (10, 40, 10, 40))
    assert classify(gt, ring)["fp_near"] == ring.sum()  # a 2 px ring is within the 3 px band


def test_accumulation_proxy():
    shape = (20, 30)
    clean_diff = np.zeros(shape, np.float32)
    left, right = mask(shape, (5, 15, 2, 12)), mask(shape, (5, 15, 18, 28))

    exact = mm.AccumulationProxy(shape)
    for gt in (left, right):
        exact.update(gt, gt, clean_diff)
    summary = exact.summary()
    assert summary["first_seen_contaminated_ratio"] == 0 and summary["any_leak_ratio"] == 0
    assert summary["observable_gt_ratio"] == 1.0 and summary["coverage_of_observable"] == 1.0

    blind = mm.AccumulationProxy(shape)  # a detector that never masks anything
    for gt in (left, left):
        blind.update(gt, np.zeros(shape, bool), np.where(gt, 0.5, 0.0).astype(np.float32))
    summary = blind.summary()
    assert summary["first_seen_contaminated_ratio"] == pytest.approx(left.mean())
    assert summary["observable_gt_ratio"] == pytest.approx(1 - left.mean())  # only `left` was ever occluded

    over = mm.AccumulationProxy(shape)  # masks everything: nothing is ever recovered
    for gt in (left, right):
        over.update(gt, np.ones(shape, bool), clean_diff)
    assert over.summary()["coverage_of_observable"] == 0.0
    assert over.summary()["never_recovered_ratio"] == pytest.approx(over.summary()["observable_gt_ratio"])


def test_worst_rows_and_paired_comparison():
    base = dict(scenario="s", phase="p")
    rows = [
        {**base, "preset": "P1", "frame_index": 0, "iou": 0.5, "tp": 5, "fp": 5, "fn": 0},
        {**base, "preset": "P1", "frame_index": 5, "iou": 1.0, "tp": 0, "fp": 0, "fn": 0},
        {**base, "preset": "P1", "frame_index": 10, "iou": 0.1, "tp": 1, "fp": 9, "fn": 0},
        {**base, "preset": "P2", "frame_index": 0, "iou": 0.6, "tp": 6, "fp": 4, "fn": 0},
        {**base, "preset": "P2", "frame_index": 5, "iou": 1.0, "tp": 0, "fp": 0, "fn": 0},
        {**base, "preset": "P2", "frame_index": 10, "iou": 0.05, "tp": 1, "fp": 19, "fn": 0},
    ]
    p1 = [r for r in rows if r["preset"] == "P1"]
    assert [r["frame_index"] for r in ev.worst_rows(p1, 5)] == [10, 0]  # the perfect frame is excluded
    paired = ev.paired_comparison(rows, ["s"])["s"]
    assert (paired["p2_better"], paired["ties"], paired["p1_better"]) == (1, 1, 1)


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_data")
    config = sl.SyntheticConfig(width=96, height=54, frame_count=12, seed=3)
    for scenario in ("moving", "leaving"):
        sl.save_sequence(scenario, config, root / scenario)
    return root


def test_end_to_end_run_on_tiny_synthetic_data(tiny_data, tmp_path):
    out = tmp_path / "eval"
    ev.main(["--data", str(tiny_data), "--output", str(out), "--scenarios", "moving", "leaving",
             "--steps", "5", "1", "--worst", "3"])
    for name in ("frame_metrics.csv", "scenario_summary.csv", "phase_summary.csv", "summary.json", "report.html",
                 "images/failure_comparison.png"):
        assert (out / name).is_file()

    with open(out / "frame_metrics.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    step5 = [r for r in rows if r["grid"] == "step5"]
    step1 = [r for r in rows if r["grid"] == "step1"]
    assert len(step5) == 2 * 2 * 3 and len(step1) == 2 * 2 * 12  # scenarios x presets x frames
    assert {int(r["frame_index"]) for r in step5} == {0, 5, 10}
    for r in rows:
        assert int(r["tp"]) + int(r["fp"]) + int(r["fn"]) + int(r["tn"]) == 96 * 54
        assert float(r["call_seconds"]) > 0

    # Recompute the pooled IoU of one configuration from the saved predictions and the GT PNGs.
    summary = json.loads((out / "summary.json").read_text())
    z = np.load(out / "predictions" / "step5_P1_moving.npz")
    seq = sl.load_sequence(tiny_data / "moving")
    tp = union = 0
    for index, packed in zip(z["indices"], z["packed"]):
        pred = np.unpackbits(packed)[: 96 * 54].reshape(54, 96).astype(bool)
        gt = seq.mask(int(index))
        tp += int((pred & gt).sum())
        union += int((pred | gt).sum())
    assert summary["grids"]["step5"]["P1"]["scenarios"]["moving"]["pooled"]["iou"] == pytest.approx(tp / union)
    assert summary["paired"]["step5"]["ALL"]["frames"] == 2 * 3

    html = (out / "report.html").read_text()
    for heading in ("Protocol", "P1 vs P2", "Worst IoU frames", "Impact on future board accumulation"):
        assert heading in html

    with pytest.raises(FileExistsError):
        ev.main(["--data", str(tiny_data), "--output", str(out), "--scenarios", "moving", "--steps", "5"])


def test_evaluation_files_do_not_import_cv2():
    for name in ("evaluate_synthetic_masks.py", "synthetic_mask_metrics.py"):
        text = (EXPERIMENT_DIR / name).read_text()
        assert "import cv2" not in text and "from cv2" not in text
