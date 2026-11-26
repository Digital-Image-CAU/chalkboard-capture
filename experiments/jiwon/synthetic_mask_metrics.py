"""Mask-evaluation metrics, aggregation and error analysis (NumPy only, no file I/O).

Conventions: masks are bool (H, W), True = instructor = positive class.

Per-frame metric rules (``c`` holds the confusion counts tp, fp, fn, tn):

* IoU        = tp / (tp + fp + fn); 1.0 when GT and prediction are both empty.
* F1         = 2tp / (2tp + fp + fn); 1.0 when GT and prediction are both empty.
* Precision  = tp / (tp + fp); undefined (NaN) when nothing is predicted.
* Recall     = tp / (tp + fn); undefined (NaN) when the GT is empty.
* FNR        = fn / (tp + fn) = 1 - recall; undefined (NaN) when the GT is empty.
* FPR        = fp / (fp + tn); defined whenever a background pixel exists.

Aggregation levels are kept apart:

* ``pooled``: confusion counts are summed over frames first, then the formulas are applied
  (large instructors weigh more; this is the global aggregate).
* ``frame_mean_all``: mean over every frame of the metrics defined for all frames
  (IoU, F1, FPR) using the empty-frame rules above.
* ``frame_mean_gt_nonempty``: mean over frames whose GT is not empty, for every metric;
  undefined values (e.g. precision of an empty prediction) are skipped and counted.
"""

from __future__ import annotations

import math

import numpy as np

from chalkboard_capture.core import morphology

METRICS = ("iou", "precision", "recall", "f1", "fpr", "fnr")
FN_CLASSES = ("fn_boundary", "fn_below_threshold", "fn_absorbed", "fn_other")
FP_CLASSES = ("fp_near", "fp_edit", "fp_ghost", "fp_trail", "fp_other")


def confusion(gt: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    """Confusion counts of two bool masks of identical shape."""
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch: GT {gt.shape} vs prediction {pred.shape}")
    if gt.dtype != np.bool_ or pred.dtype != np.bool_:
        raise TypeError("masks must have bool dtype")
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(gt)) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": gt.size - tp - fp - fn}


def _ratio(numerator: int, denominator: int) -> float:
    return math.nan if denominator == 0 else numerator / denominator


def metrics_from_counts(c: dict) -> dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {
        "iou": 1.0 if tp + fp + fn == 0 else tp / (tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn),
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, tp + fn),
    }


def _nanmean(values) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    return math.nan if arr.size == 0 else float(arr.mean())


def aggregate(rows: list[dict]) -> dict:
    """Aggregate per-frame rows (counts + metrics + ``gt_area``/``pred_area``) of one group."""
    if not rows:
        raise ValueError("no rows to aggregate")
    totals = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    nonempty = [r for r in rows if r["tp"] + r["fn"] > 0]
    empty = [r for r in rows if r["tp"] + r["fn"] == 0]
    out = {
        "n_frames": len(rows),
        "n_gt_nonempty": len(nonempty),
        "n_gt_empty": len(empty),
        "counts": totals,
        "pooled": metrics_from_counts(totals),
        "frame_mean_all": {k: _nanmean(r[k] for r in rows) for k in ("iou", "f1", "fpr")},
        "frame_mean_gt_nonempty": {k: _nanmean(r[k] for r in nonempty) for k in METRICS},
        "precision_defined_frames": sum(1 for r in nonempty if not math.isnan(r["precision"])),
        "empty_gt": {
            "frames": len(empty),
            "frames_with_prediction": sum(1 for r in empty if r["fp"] > 0),
            "mean_predicted_area_ratio": _nanmean(r["fp"] / (r["fp"] + r["tn"]) for r in empty),
        },
    }
    return out


def scenario_mean(per_scenario: dict[str, dict]) -> dict[str, float]:
    """Unweighted mean over scenarios of the pooled metrics (each scenario counts once)."""
    return {k: _nanmean(v["pooled"][k] for v in per_scenario.values()) for k in METRICS}


def band_masks(gt: np.ndarray, band: int) -> tuple[np.ndarray, np.ndarray]:
    """(inside, near): GT eroded by ``band`` pixels and GT dilated by ``band`` pixels."""
    size = 2 * band + 1
    return morphology.erode(gt, size), morphology.dilate(gt, size)


def classify_errors(
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    contrast_diff: np.ndarray,
    sample_gt_fraction: np.ndarray,
    previous_gt: np.ndarray | None,
    edit_zone: np.ndarray | None,
    detector_threshold: float = 0.12,
    band: int = 3,
) -> dict[str, int]:
    """Partition every false negative and false positive pixel into one cause class.

    FN (instructor pixel not masked), first matching class wins:
      fn_boundary         within ``band`` pixels inside the GT silhouette edge
      fn_below_threshold  interior, frame differs from the clean board by <= detector threshold
      fn_absorbed         interior, instructor covered >= 50% of the background samples here
      fn_other            remaining interior misses (e.g. removed by morphological cleanup)
    FP (background pixel masked):
      fp_near             within ``band`` pixels outside the GT silhouette (dilation overshoot)
      fp_edit             far from GT, in a region where the board differs from a background sample
      fp_ghost            far from GT, instructor covered >= 50% of the background samples here
      fp_trail            far from GT, instructor was here in the previous evaluated frame
      fp_other            remaining far false alarms
    """
    inside, near = band_masks(gt, band)
    fn = gt & ~pred
    fp = pred & ~gt
    out = dict.fromkeys(FN_CLASSES + FP_CLASSES, 0)

    interior = fn & inside
    below = interior & (contrast_diff <= detector_threshold)
    absorbed = interior & ~below & (sample_gt_fraction >= 0.5)
    out["fn_boundary"] = int(np.count_nonzero(fn & ~inside))
    out["fn_below_threshold"] = int(np.count_nonzero(below))
    out["fn_absorbed"] = int(np.count_nonzero(absorbed))
    out["fn_other"] = int(np.count_nonzero(interior)) - out["fn_below_threshold"] - out["fn_absorbed"]

    far = fp & ~near
    edit = far & edit_zone if edit_zone is not None else np.zeros_like(far)
    ghost = far & ~edit & (sample_gt_fraction >= 0.5)
    trail = far & ~edit & ~ghost & (previous_gt if previous_gt is not None else False)
    out["fp_near"] = int(np.count_nonzero(fp & near))
    out["fp_edit"] = int(np.count_nonzero(edit))
    out["fp_ghost"] = int(np.count_nonzero(ghost))
    out["fp_trail"] = int(np.count_nonzero(trail))
    out["fp_other"] = int(np.count_nonzero(far)) - out["fp_edit"] - out["fp_ghost"] - out["fp_trail"]
    return out


class AccumulationProxy:
    """What a naive 'copy pixels where the mask is False' accumulator would inherit.

    This is an analysis proxy for one stable board state, not an implementation of
    ``BoardAccumulator``. A pixel is *contaminated* when an accepted (unmasked) pixel really
    shows the instructor: a false negative whose frame value differs visibly from the clean board.
    """

    def __init__(self, shape: tuple[int, int]):
        self.observable_gt = np.zeros(shape, bool)
        self.known_pred = np.zeros(shape, bool)
        self.first_bad = np.zeros(shape, bool)
        self.last_bad = np.zeros(shape, bool)
        self.any_bad = np.zeros(shape, bool)
        self.frames = 0

    def update(self, gt: np.ndarray, pred: np.ndarray, contrast_diff: np.ndarray, visible_diff: float = 0.05) -> None:
        accepted = ~pred
        bad = gt & accepted & (contrast_diff > visible_diff)
        new = accepted & ~self.known_pred
        self.first_bad[new] = bad[new]
        self.last_bad[accepted] = bad[accepted]
        self.known_pred |= accepted
        self.observable_gt |= ~gt
        self.any_bad |= bad
        self.frames += 1

    def summary(self) -> dict[str, float]:
        n = self.known_pred.size
        observable = int(np.count_nonzero(self.observable_gt))
        known = int(np.count_nonzero(self.known_pred))
        recovered = int(np.count_nonzero(self.known_pred & self.observable_gt))
        return {
            "frames": self.frames,
            "observable_gt_ratio": observable / n,
            "known_pred_ratio": known / n,
            "coverage_of_observable": _ratio(recovered, observable),
            "never_recovered_ratio": int(np.count_nonzero(self.observable_gt & ~self.known_pred)) / n,
            "first_seen_contaminated_ratio": int(np.count_nonzero(self.first_bad & self.known_pred)) / n,
            "last_seen_contaminated_ratio": int(np.count_nonzero(self.last_bad & self.known_pred)) / n,
            "any_leak_ratio": int(np.count_nonzero(self.any_bad)) / n,
            "first_seen_contaminated_of_known": _ratio(int(np.count_nonzero(self.first_bad & self.known_pred)), known),
        }
