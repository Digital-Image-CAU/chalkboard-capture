"""Evaluate the production OfflineInstructorMasker (P1 and P2) on synthetic lecture scenarios.

The masker is used unmodified. Frames and ground-truth masks come from the data written by
``generate_synthetic_lecture.py``; nothing in the data folder is modified. Run from the
repository root:

    .venv/bin/python -B experiments/jiwon/evaluate_synthetic_masks.py

Evaluation grids (``--steps``): ``step5`` evaluates every 5th frame (the masker's default grid
and the one used for all images); ``step1`` evaluates every frame. The grid also defines the
background sample grid of the masker (same step phase), so the two grids are different masker
configurations, not just different subsets of the same predictions.

Outputs (default ``outputs/stage3/synthetic_eval/``): frame_metrics.csv, scenario_summary.csv,
phase_summary.csv, summary.json, report.html, predictions/*.npz and images/. Existing non-empty
output folders are refused unless ``--force`` (files are overwritten, never deleted).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from html import escape
from pathlib import Path
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.core import morphology
from chalkboard_capture.video.mask import OfflineInstructorMasker
from synthetic_board import quantize
import synthetic_lecture as sl
import synthetic_mask_metrics as mm

PRESETS = ("P1", "P2")
CONTAMINATION_THRESHOLD = 0.05  # visible difference from the clean board
EDIT_DIFF_THRESHOLD = 0.05  # board change between the target and a background sample
ERROR_CLASSES = mm.FN_CLASSES + mm.FP_CLASSES
COUNT_KEYS = ("tp", "fp", "fn", "tn")
ROW_FIELDS = (
    "grid", "preset", "scenario", "frame_index", "time_seconds", "phase", "board_state", "tool",
    "gt_area", "pred_area", *COUNT_KEYS, *mm.METRICS, "gt_empty",
    "n_samples", "background_reused", "call_seconds", "reader_seconds", "reader_calls", *ERROR_CLASSES,
)


class TimedReader:
    """Wraps a frame reader and accumulates the time spent reading (I/O is not the algorithm)."""

    def __init__(self, reader):
        self._reader = reader
        self.seconds = 0.0
        self.calls = 0

    def __call__(self, index):
        start = perf_counter()
        try:
            return self._reader(index)
        finally:
            self.seconds += perf_counter() - start
            self.calls += 1


class PackedMasks:
    """Read-only list of bool masks stored bit-packed (8x less memory than a list of bool arrays)."""

    def __init__(self, masks, shape: tuple[int, int]):
        self.shape = shape
        self._packed = [pack(m) for m in masks]

    def __len__(self) -> int:
        return len(self._packed)

    def __getitem__(self, index: int) -> np.ndarray:
        return unpack(self._packed[index], self.shape)


class ScenarioData:
    """One saved scenario: frames (lazy), all GT masks (bit-packed), and clean boards by state."""

    def __init__(self, directory: Path):
        self.name = directory.name
        self.seq = sl.load_sequence(directory)
        self.meta = self.seq.metadata["frames"]
        self.shape = (self.seq.height, self.seq.width)
        self.gt = PackedMasks((self.seq.mask(i) for i in range(self.seq.frame_count)), self.shape)
        self._boards: dict[int, np.ndarray] = {}

    def board_state(self, state: int) -> np.ndarray:
        if state not in self._boards:
            info = self.seq.metadata["board_states"][state]
            self._boards[state] = io.read_image(self.seq.directory / info["file"])
        return self._boards[state]

    def clean_frame(self, index: int) -> np.ndarray:
        """Board of this frame under this frame's illumination, without noise or instructor."""
        m = self.meta[index]
        light = sl.illumination_field(
            self.shape, sl.Illumination(m["illumination_gain"], m["illumination_gradient"], m["illumination_angle"]))
        return quantize(self.board_state(m["board_state"]) * light[..., None])

    def edit_zone(self, index: int, samples: tuple[int, ...]) -> np.ndarray | None:
        """Where the board differs between the target frame and any background sample."""
        state = self.meta[index]["board_state"]
        others = {self.meta[s]["board_state"] for s in samples} - {state}
        if not others:
            return None
        current = self.board_state(state)
        zone = np.zeros(self.shape, bool)
        for other in others:
            zone |= np.abs(current - self.board_state(other)).max(axis=-1) > EDIT_DIFF_THRESHOLD
        return morphology.dilate(zone, 9)


def pack(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask.ravel())


def unpack(packed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(bool)


def evaluate_scenario(data: ScenarioData, grid: str, step: int, preset: str, processing_size, band: int):
    """Run one masker over one scenario; return (rows, packed predictions, proxy summary, settings)."""
    seq = data.seq
    reader = TimedReader(seq.frame_reader)
    masker = OfflineInstructorMasker(
        reader, fps=seq.fps, frame_count=seq.frame_count, step=step, start=0, stop=None,
        preset=preset, processing_size=processing_size)
    final_segment = seq.metadata["board_segments"][-1]
    proxy = mm.AccumulationProxy(data.shape)
    rows, packed = [], {}
    previous_samples = None
    for index in range(0, seq.frame_count, step):
        frame = seq.frame(index)
        if masker.next_frame_index != index:
            raise RuntimeError(f"masker expects frame {masker.next_frame_index}, evaluation is at {index}")
        reader_before, calls_before = reader.seconds, reader.calls
        start = perf_counter()
        pred = masker.mask_frame(index, frame)
        elapsed = perf_counter() - start
        gt = data.gt[index]
        if pred.shape != gt.shape or pred.dtype != np.bool_:
            raise RuntimeError(f"prediction {pred.shape}/{pred.dtype} does not match GT {gt.shape}")
        samples = masker.last_sample_indices
        if index in samples or any(s % step for s in samples):
            raise RuntimeError("background samples must exclude the target and lie on the step grid")

        counts = mm.confusion(gt, pred)
        contrast_diff = np.abs(frame - data.clean_frame(index)).max(axis=-1)
        sample_fraction = (np.mean([data.gt[s] for s in samples], axis=0, dtype=np.float32)
                           if samples else np.zeros(data.shape, np.float32))
        errors = mm.classify_errors(
            gt, pred, contrast_diff=contrast_diff, sample_gt_fraction=sample_fraction,
            previous_gt=data.gt[index - step] if index >= step else None,
            edit_zone=data.edit_zone(index, samples), detector_threshold=masker.settings["threshold"], band=band)
        if (sum(errors[k] for k in mm.FN_CLASSES) != counts["fn"]
                or sum(errors[k] for k in mm.FP_CLASSES) != counts["fp"]):
            raise RuntimeError("error classes do not partition the false negatives/positives")
        if index >= final_segment["first_frame"]:
            proxy.update(gt, pred, contrast_diff, CONTAMINATION_THRESHOLD)

        m = data.meta[index]
        rows.append({
            "grid": grid, "preset": preset, "scenario": data.name, "frame_index": index,
            "time_seconds": m["time_seconds"], "phase": m["phase"], "board_state": m["board_state"], "tool": m["tool"],
            "gt_area": counts["tp"] + counts["fn"], "pred_area": counts["tp"] + counts["fp"],
            **counts, **mm.metrics_from_counts(counts), "gt_empty": counts["tp"] + counts["fn"] == 0,
            "n_samples": len(samples), "background_reused": samples == previous_samples,
            "call_seconds": elapsed, "reader_seconds": reader.seconds - reader_before,
            "reader_calls": reader.calls - calls_before, **errors,
        })
        previous_samples = samples
        packed[index] = pack(pred)
    return rows, packed, proxy.summary(), masker.settings


def timing_stats(rows: list[dict]) -> dict:
    calls = np.array([r["call_seconds"] for r in rows])
    reader = np.array([r["reader_seconds"] for r in rows])
    return {
        "frames": len(rows), "total_seconds": float(calls.sum()), "mean_seconds": float(calls.mean()),
        "median_seconds": float(np.median(calls)), "p95_seconds": float(np.percentile(calls, 95)),
        "max_seconds": float(calls.max()), "reader_share": float(reader.sum() / calls.sum()) if calls.sum() else math.nan,
        "background_reused_fraction": float(np.mean([r["background_reused"] for r in rows])),
        "first_call_seconds": float(calls[0]),
    }


def error_totals(rows: list[dict]) -> dict:
    counts = {k: int(sum(r[k] for r in rows)) for k in ERROR_CLASSES}
    fn, fp = sum(counts[k] for k in mm.FN_CLASSES), sum(counts[k] for k in mm.FP_CLASSES)
    shares = {}
    for k in ERROR_CLASSES:
        total = fn if k in mm.FN_CLASSES else fp
        shares[k] = counts[k] / total if total else math.nan
    return {"counts": counts, "shares": shares}


def group_summary(rows: list[dict]) -> dict:
    return {**mm.aggregate(rows), "timing": timing_stats(rows), "errors": error_totals(rows)}


def paired_comparison(rows: list[dict], scenarios) -> dict:
    """Frame-by-frame P1 vs P2 IoU on identical frames (a tie is |difference| < 1e-9)."""
    by_key = {(r["preset"], r["scenario"], r["frame_index"]): r["iou"] for r in rows}
    out = {}
    for sc in [*scenarios, "ALL"]:
        diffs = [by_key[("P2", s, i)] - by_key[("P1", s, i)] for (pr, s, i) in by_key
                 if pr == "P1" and (sc == "ALL" or s == sc)]
        d = np.array(diffs)
        out[sc] = {"frames": len(d), "p2_better": int((d > 1e-9).sum()), "ties": int((np.abs(d) <= 1e-9).sum()),
                   "p1_better": int((d < -1e-9).sum()), "mean_iou_difference_p2_minus_p1": float(d.mean())}
    return out


def clean(value):
    """JSON-safe copy: NaN -> None, numpy scalars -> Python."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


# --- Images ----------------------------------------------------------------------------

def error_overlay(frame: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """TP green, FP red, FN blue, blended over the input frame."""
    out = frame.copy()
    for region, color in ((gt & pred, (0.0, 0.85, 0.1)), (pred & ~gt, (1.0, 0.0, 0.0)), (gt & ~pred, (0.1, 0.3, 1.0))):
        out[region] = 0.45 * out[region] + 0.55 * np.array(color, np.float32)
    return out


def mask_rgb(mask: np.ndarray) -> np.ndarray:
    return np.repeat(mask[..., None], 3, axis=2).astype(np.float32)


def triplet_image(frame, gt, pred) -> np.ndarray:
    """GT mask | predicted mask | error overlay, separated by thin grey bars."""
    bar = np.full((frame.shape[0], 4, 3), 0.5, np.float32)
    return np.concatenate([mask_rgb(gt), bar, mask_rgb(pred), bar, error_overlay(frame, gt, pred)], axis=1)


def thumbnail(image: np.ndarray, width: int = 320) -> np.ndarray:
    step = max(1, image.shape[1] // width)
    return image[::step, ::step]


# --- Worst frames ----------------------------------------------------------------------

def dominant_error(row: dict) -> str:
    counts = {k: row[k] for k in ERROR_CLASSES}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "none"


def worst_rows(rows: list[dict], limit: int) -> list[dict]:
    """Lowest IoU first (ties: larger union first); perfect frames are excluded."""
    candidates = [r for r in rows if r["iou"] < 1.0]
    return sorted(candidates, key=lambda r: (r["iou"], -(r["tp"] + r["fp"] + r["fn"])))[:limit]


# --- Report ----------------------------------------------------------------------------

def fmt(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def table(headers, body_rows) -> str:
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body_rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def metric_cells(pooled: dict) -> list[str]:
    return [fmt(pooled[k]) for k in mm.METRICS]


def block_of(grids: dict, grid: str, preset: str, scenario: str) -> dict:
    block = grids[grid][preset]
    return block["overall"] if scenario == "ALL" else block["scenarios"][scenario]


def write_report(out: Path, summary: dict, worst: dict, scenarios, primary: str) -> Path:
    grids = summary["grids"]
    p = grids[primary]
    parts: list[str] = []
    add = parts.append

    add("<h1>OfflineInstructorMasker evaluation on synthetic lecture data</h1>")
    add("<p>Production <code>OfflineInstructorMasker</code> (presets P1 and P2, unmodified) against pixel-exact ground-truth "
        "instructor masks. Positive class = instructor. All numbers are computed from <code>frame_metrics.csv</code>.</p>")

    add("<h2>1. Protocol</h2><ul>")
    for line in summary["protocol"]["notes"]:
        add(f"<li>{escape(line)}</li>")
    add("</ul>")
    add(table(["Setting", "Value"], [[escape(k), escape(str(v))] for k, v in summary["protocol"]["settings"].items()]))

    add("<h2>2. Overall results</h2>")
    add("<p><b>Pooled</b>: confusion counts summed over all frames, then metrics computed (large instructors weigh more). "
        "<b>Frame mean</b>: mean of per-frame metrics over frames with non-empty GT (undefined values skipped). "
        "<b>Scenario mean</b>: unweighted mean of the per-scenario pooled metrics. "
        "<b>Frame mean (all frames)</b> applies the empty-frame rules (empty GT and empty prediction count as 1.0).</p>")
    rows = []
    for grid in grids:
        for preset in PRESETS:
            block = grids[grid][preset]
            o, sm, allm = block["overall"], block["scenario_mean"], block["overall"]["frame_mean_all"]
            rows.append([grid, preset, "pooled", *metric_cells(o["pooled"])])
            rows.append([grid, preset, "frame mean (GT non-empty)", *[fmt(o["frame_mean_gt_nonempty"][k]) for k in mm.METRICS]])
            rows.append([grid, preset, "scenario mean of pooled", *[fmt(sm[k]) for k in mm.METRICS]])
            rows.append([grid, preset, "frame mean (all frames)", fmt(allm["iou"]), "n/a", "n/a", fmt(allm["f1"]), fmt(allm["fpr"], 5), "n/a"])
    add(table(["Grid", "Preset", "Aggregation", "IoU", "Precision", "Recall", "F1", "FPR", "FNR"], rows))

    for grid in grids:
        label = "sampled grid, every 5th frame" if grid == "step5" else "all frames" if grid == "step1" else "custom grid"
        add(f"<h2>3. Per-scenario results: {escape(grid)} ({label})</h2>")
        rows = []
        for sc in scenarios:
            for preset in PRESETS:
                s = block_of(grids, grid, preset, sc)
                rows.append([sc, preset, s["n_frames"], s["n_gt_empty"], *metric_cells(s["pooled"]),
                             fmt(s["frame_mean_gt_nonempty"]["iou"]), fmt(s["timing"]["mean_seconds"], 3)])
        add(table(["Scenario", "Preset", "Frames", "Empty-GT frames", "IoU", "Precision", "Recall", "F1", "FPR", "FNR",
                   "Frame-mean IoU (GT non-empty)", "Mean call s"], rows))

    add("<h2>4. P1 vs P2</h2><p>Pooled P2 minus P1 (positive dIoU, dF1, dPrecision, dRecall: P2 better; positive dFPR, dFNR: P2 worse).</p>")
    rows = []
    for grid in grids:
        for sc in [*scenarios, "ALL"]:
            a, b = (block_of(grids, grid, pr, sc)["pooled"] for pr in PRESETS)
            rows.append([grid, sc, *[fmt(b[k] - a[k]) if not (math.isnan(a[k]) or math.isnan(b[k])) else "n/a" for k in mm.METRICS]])
    add(table(["Grid", "Scenario", "dIoU", "dPrecision", "dRecall", "dF1", "dFPR", "dFNR"], rows))
    add("<p>Paired comparison on identical frames (IoU of each frame; tie = difference below 1e-9). With one synthetic seed per "
        "scenario these counts describe this data set only; no confidence intervals are claimed.</p>")
    rows = []
    for grid in grids:
        for sc, q in summary["paired"][grid].items():
            rows.append([grid, sc, q["frames"], q["p2_better"], q["ties"], q["p1_better"], fmt(q["mean_iou_difference_p2_minus_p1"])])
    add(table(["Grid", "Scenario", "Frames", "P2 better", "Ties", "P1 better", "Mean IoU difference (P2 - P1)"], rows))

    add(f"<h2>5. Scenario phases ({escape(primary)}, pooled)</h2>")
    rows = []
    for key in p["P1"]["phases"]:
        for preset in PRESETS:
            s = p[preset]["phases"][key]
            rows.append([escape(key), preset, s["n_frames"], *metric_cells(s["pooled"])])
    add(table(["Scenario / phase", "Preset", "Frames", "IoU", "Precision", "Recall", "F1", "FPR", "FNR"], rows))

    add(f"<h2>6. Error breakdown ({escape(primary)})</h2>")
    add("<p>Every false negative (FN) and false positive (FP) pixel is assigned to exactly one class; class columns are shares "
        "of the FN or FP pixels of the group. FN classes: <code>fn_boundary</code> = within 3 px inside the GT edge; "
        "<code>fn_below_threshold</code> = interior pixel whose true difference from the clean board is not above the detector "
        "threshold (undetectable by differencing); <code>fn_absorbed</code> = the instructor covered at least half of the "
        "background samples at that pixel (the median absorbed it); <code>fn_other</code> = the rest (e.g. removed by cleanup). "
        "FP classes: <code>fp_near</code> = within 3 px outside the GT edge (dilation overshoot); <code>fp_edit</code> = far "
        "from the GT where the board differs from a background sample; <code>fp_ghost</code> = instructor covered at least half "
        "of the samples there (background ghost); <code>fp_trail</code> = instructor was there in the previous evaluated frame "
        "(frame-difference trail); <code>fp_other</code> = the rest.</p>")
    rows = []
    for sc in scenarios:
        for preset in PRESETS:
            s = block_of(grids, primary, preset, sc)
            e = s["errors"]
            fn_px = sum(e["counts"][k] for k in mm.FN_CLASSES)
            fp_px = sum(e["counts"][k] for k in mm.FP_CLASSES)
            rows.append([sc, preset, f"{fn_px / s['n_frames']:.0f}", f"{fp_px / s['n_frames']:.0f}",
                         *[fmt(e["shares"][k], 2) for k in ERROR_CLASSES]])
    add(table(["Scenario", "Preset", "FN px/frame", "FP px/frame", *ERROR_CLASSES], rows))

    add(f"<h2>7. Frames without instructor in the GT ({escape(primary)})</h2>")
    add("<p>Precision, recall and FNR are undefined on these frames. A frame is a false alarm if the prediction has any pixel.</p>")
    rows = []
    for sc in scenarios:
        for preset in PRESETS:
            e = block_of(grids, primary, preset, sc)["empty_gt"]
            if e["frames"]:
                rows.append([sc, preset, e["frames"], e["frames_with_prediction"], fmt(e["mean_predicted_area_ratio"], 5)])
    add(table(["Scenario", "Preset", "Empty-GT frames", "Frames with predicted pixels", "Mean predicted area ratio"], rows))

    add("<h2>8. Processing time</h2>")
    add("<p>Wall time of <code>mask_frame</code> on this machine, one run (no repetitions, so treat differences below about 20% "
        "as noise). It includes decoding the background sample PNGs through the frame reader (<i>reader share</i>). "
        "<i>Background reused</i> is the fraction of calls whose background sample set equalled the previous call's, so the "
        "masker skipped the median; this is common on the step1 grid, so step1 timings are not comparable with step5.</p>")
    rows = []
    for grid in grids:
        for preset in PRESETS:
            for sc in [*scenarios, "ALL"]:
                t = block_of(grids, grid, preset, sc)["timing"]
                rows.append([grid, preset, sc, t["frames"], fmt(t["total_seconds"], 2), fmt(t["mean_seconds"], 3),
                             fmt(t["median_seconds"], 3), fmt(t["p95_seconds"], 3), fmt(t["reader_share"], 2),
                             fmt(t["background_reused_fraction"], 2)])
    add(table(["Grid", "Preset", "Scenario", "Frames", "Total s", "Mean s", "Median s", "P95 s", "Reader share",
               "Background reused"], rows))

    add("<h2>9. Worst IoU frames</h2>")
    add(f"<p>Grid {escape(primary)}. Ranked by IoU ascending, perfect frames excluded. <i>Dominant error</i> is the largest error "
        "class by pixel count (an automatic label, not a diagnosis). Images: left = GT mask, middle = predicted mask, right = "
        "overlay on the input frame (green = TP, red = FP, blue = FN).</p>")
    for preset in PRESETS:
        add(f"<h3>{preset}: worst frame of each scenario</h3>")
        rows = [[r["scenario"], r["frame_index"], r["phase"], fmt(r["iou"], 3), r["gt_area"], r["pred_area"], r["fp"], r["fn"],
                 r["n_samples"], escape(dominant_error(r)),
                 f'<a href="{r["image"]}"><img src="{r["image"]}" width="480"></a>'] for r in worst[preset]["per_scenario"]]
        add(table(["Scenario", "Frame", "Phase", "IoU", "GT px", "Pred px", "FP px", "FN px", "Samples", "Dominant error",
                   "GT | Pred | Overlay"], rows))
        add(f"<h3>{preset}: lowest-IoU frames overall</h3>")
        rows = [[r["scenario"], r["frame_index"], r["phase"], fmt(r["iou"], 3), r["gt_area"], r["pred_area"], r["fp"], r["fn"],
                 escape(dominant_error(r)), f'<a href="{r["image"]}"><img src="{r["image"]}" width="360"></a>']
                for r in worst[preset]["overall"]]
        add(table(["Scenario", "Frame", "Phase", "IoU", "GT px", "Pred px", "FP px", "FN px", "Dominant error",
                   "GT | Pred | Overlay"], rows))

    add("<h2>10. Failure case comparison: P1 vs P2</h2>")
    add("<p>One row per scenario, at the frame with the lowest P1 IoU. Columns: input frame, P1 error overlay, P2 error overlay.</p>")
    add('<img src="images/failure_comparison.png" style="max-width:100%">')
    rows = [[r["scenario"], r["frame_index"], fmt(r["p1_iou"], 3), fmt(r["p2_iou"], 3)] for r in worst["comparison"]]
    add(table(["Scenario", "Frame", "P1 IoU", "P2 IoU"], rows))

    add("<h2>11. Impact on future board accumulation</h2>")
    add("<p>A naive accumulator that copies pixels where the predicted mask is False, evaluated on the last (stable) board state "
        "of each scenario. This is an analysis proxy, not <code>BoardAccumulator</code>. <i>Observable</i> = pixels unoccluded in "
        "the GT in at least one frame of the segment. <i>Coverage</i> = share of observable pixels that the prediction also leaves "
        "unmasked at least once. <i>Contaminated</i> = accepted pixels that really show the instructor (difference from the clean "
        "board above 0.05) when first seen, last seen, or in any frame, as a share of all image pixels.</p>")
    rows = []
    for sc in scenarios:
        for preset in PRESETS:
            x = block_of(grids, primary, preset, sc)["proxy"]
            rows.append([sc, preset, x["frames"], fmt(x["observable_gt_ratio"], 3), fmt(x["coverage_of_observable"], 3),
                         fmt(x["never_recovered_ratio"], 4), fmt(x["first_seen_contaminated_ratio"], 4),
                         fmt(x["last_seen_contaminated_ratio"], 4), fmt(x["any_leak_ratio"], 4)])
    add(table(["Scenario", "Preset", "Frames in segment", "Observable", "Coverage", "Observable but never recovered",
               "Contaminated (first seen)", "Contaminated (last seen)", "Contaminated (any frame)"], rows))
    for line in summary["implications"]:
        add(f"<p>{escape(line)}</p>")

    html = ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Synthetic mask evaluation</title>"
            "<style>body{font-family:sans-serif;margin:24px;max-width:1500px}table{border-collapse:collapse;margin:8px 0;"
            "font-size:13px}td,th{border:1px solid #bbb;padding:3px 7px;text-align:left}th{background:#f0f0f0}"
            "code{background:#eee}</style>" + "".join(parts) + "</html>")
    path = out / "report.html"
    path.write_text(html)
    return path


def make_implications(summary: dict, scenarios, primary: str) -> list[str]:
    p = summary["grids"][primary]
    lines = []
    for preset in PRESETS:
        o = p[preset]["overall"]
        e = o["errors"]["shares"]
        leaks = [p[preset]["scenarios"][sc]["proxy"]["first_seen_contaminated_ratio"] for sc in scenarios]
        cover = [p[preset]["scenarios"][sc]["proxy"]["coverage_of_observable"] for sc in scenarios]
        worst_leak = max(zip(leaks, scenarios))
        lines.append(
            f"{preset}: pooled FNR {fmt(o['pooled']['fnr'])} and FPR {fmt(o['pooled']['fpr'], 5)}. Missed instructor pixels are "
            f"the dangerous error for accumulation because accepted pixels are copied into the board; the largest first-seen "
            f"contamination is {fmt(worst_leak[0], 4)} of the image, in scenario '{worst_leak[1]}'. Over-masking costs recoverable "
            f"area instead: the mean coverage of observable pixels over scenarios is {fmt(float(np.mean(cover)), 3)}. Shares of FN "
            f"pixels: boundary {fmt(e['fn_boundary'], 2)}, below detector threshold {fmt(e['fn_below_threshold'], 2)}, absorbed by "
            f"the median {fmt(e['fn_absorbed'], 2)}, other {fmt(e['fn_other'], 2)}.")
    lines.append("Boundary misses are thin and can be reduced by dilating the mask before accumulation. Interior misses (below the "
                 "detector threshold, or absorbed by the median) are not fixed by dilation; they need an accumulator that rejects "
                 "contaminated observations, for example a temporal median or mode over several unmasked frames, or a background "
                 "model that is not built from instructor-covered frames.")
    lines.append("False alarms far from the instructor (ghosts, trails, board edits) shrink the area that can be recovered and, for "
                 "writing and erasing, can hide real board changes from a change-detection step; they do not contaminate the board.")
    lines.append("No scene boundaries are given to the masker in this evaluation, so the writing, erasing and lecture scenarios also "
                 "show how board edits disturb the median background.")
    return lines


# --- Main ------------------------------------------------------------------------------

def write_csv(path: Path, fieldnames, rows) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if isinstance(row.get(k), float) and math.isnan(row[k]) else row.get(k)) for k in fieldnames})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("outputs/stage3/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic_eval"))
    parser.add_argument("--scenarios", nargs="+", default=list(sl.SCENARIOS),
                        help="scenario folders under --data (V1 names by default; any saved V1/V2 scenario works)")
    parser.add_argument("--steps", nargs="+", type=int, default=[5, 1], help="evaluation grids; the first is the primary one")
    parser.add_argument("--processing-size", nargs=2, type=int, default=None, metavar=("W", "H"),
                        help="masker processing size (default: the native data size)")
    parser.add_argument("--band", type=int, default=3, help="boundary band in pixels for the error classes")
    parser.add_argument("--worst", type=int, default=10, help="lowest-IoU frames listed per preset")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    missing = [sc for sc in args.scenarios if not (args.data / sc / "metadata.json").is_file()]
    if missing:
        parser.error(f"no saved scenario (metadata.json) for: {', '.join(missing)} under {args.data}")

    out = args.output
    if out.exists() and any(out.iterdir()) and not args.force:
        raise FileExistsError(f"{out} is not empty; choose another --output or pass --force")
    for sub in ("predictions", "images/triplets"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    scenarios = tuple(args.scenarios)
    grids = [f"step{s}" for s in args.steps]
    primary = grids[0]

    all_rows: list[dict] = []
    proxies: dict = {}
    settings: dict = {}
    primary_preds: dict = {}
    datasets_info: dict = {}
    for sc in scenarios:
        data = ScenarioData(args.data / sc)
        size = tuple(args.processing_size) if args.processing_size else (data.seq.width, data.seq.height)
        datasets_info[sc] = {"width": data.seq.width, "height": data.seq.height, "frames": data.seq.frame_count,
                             "fps": data.seq.fps, "seed": data.seq.metadata["config"]["seed"]}
        for grid, step in zip(grids, args.steps):
            for preset in PRESETS:
                rows, packed, proxy, config = evaluate_scenario(data, grid, step, preset, size, args.band)
                all_rows.extend(rows)
                proxies[(grid, preset, sc)] = proxy
                settings[preset] = config
                indices = np.array(sorted(packed))
                np.savez_compressed(out / "predictions" / f"{grid}_{preset}_{sc}.npz", indices=indices,
                                    shape=np.array(data.shape), packed=np.stack([packed[i] for i in indices]))
                if grid == primary:
                    primary_preds[(preset, sc)] = packed
                print(f"{grid} {preset} {sc:13s} frames={len(rows):3d} mean call {timing_stats(rows)['mean_seconds']:.3f}s "
                      f"pooled IoU={mm.aggregate(rows)['pooled']['iou']:.4f}", flush=True)

    summary_grids: dict = {}
    for grid in grids:
        summary_grids[grid] = {}
        for preset in PRESETS:
            sel = [r for r in all_rows if r["grid"] == grid and r["preset"] == preset]
            per_scenario = {sc: {**group_summary([r for r in sel if r["scenario"] == sc]), "proxy": proxies[(grid, preset, sc)]}
                            for sc in scenarios}
            phases = {}
            for sc in scenarios:
                for phase in dict.fromkeys(r["phase"] for r in sel if r["scenario"] == sc):
                    phases[f"{sc}/{phase}"] = group_summary([r for r in sel if r["scenario"] == sc and r["phase"] == phase])
            summary_grids[grid][preset] = {"overall": group_summary(sel), "scenario_mean": mm.scenario_mean(per_scenario),
                                           "scenarios": per_scenario, "phases": phases}

    worst: dict = {"comparison": []}
    for preset in PRESETS:
        sel = [r for r in all_rows if r["grid"] == primary and r["preset"] == preset]
        found = [worst_rows([r for r in sel if r["scenario"] == sc], 1) for sc in scenarios]
        worst[preset] = {"per_scenario": [dict(f[0]) for f in found if f], "overall": worst_rows(sel, args.worst)}
    cache: dict = {}

    def scenario_data(name: str) -> ScenarioData:
        if name not in cache:
            cache[name] = ScenarioData(args.data / name)
        return cache[name]

    for preset in PRESETS:
        for r in [*worst[preset]["per_scenario"], *worst[preset]["overall"]]:
            sc, idx = r["scenario"], r["frame_index"]
            data = scenario_data(sc)
            pred = unpack(primary_preds[(preset, sc)][idx], data.shape)
            name = f"images/triplets/{primary}_{preset}_{sc}_f{idx:04d}.png"
            io.write_image(out / name, triplet_image(data.seq.frame(idx), data.gt[idx], pred))
            r["image"] = name
    comparison_rows = []
    for r1 in worst["P1"]["per_scenario"]:
        sc, idx = r1["scenario"], r1["frame_index"]
        data = scenario_data(sc)
        frame, gt = data.seq.frame(idx), data.gt[idx]
        preds = {pr: unpack(primary_preds[(pr, sc)][idx], data.shape) for pr in PRESETS}
        comparison_rows.append(np.concatenate([thumbnail(frame), thumbnail(error_overlay(frame, gt, preds["P1"])),
                                               thumbnail(error_overlay(frame, gt, preds["P2"]))], axis=1))
        p2 = next(r for r in all_rows if (r["grid"], r["preset"], r["scenario"], r["frame_index"]) == (primary, "P2", sc, idx))
        worst["comparison"].append({"scenario": sc, "frame_index": idx, "p1_iou": r1["iou"], "p2_iou": p2["iou"]})
    if comparison_rows:
        io.write_image(out / "images" / "failure_comparison.png", np.concatenate(comparison_rows, axis=0))

    first = datasets_info[scenarios[0]]
    notes = [
        f"Data: the saved scenarios of generate_synthetic_lecture.py ({first['width']}x{first['height']}, {first['frames']} frames, "
        f"{first['fps']} fps, seed {first['seed']}); opened read-only.",
        "Masker: production OfflineInstructorMasker with default settings except the preset: threshold 0.12, +/-10 s, at most 20 "
        "background samples excluding the target, cache 24, no scene boundaries. P1 = cleanup 3/9/0.01/5 and P2 = 1/15/0.02/5 "
        "(opening / closing / minimum area ratio / dilation).",
        "Frame indices: predictions are requested with mask_frame(index, frame) for index = 0, step, 2*step, ...; the masker rejects any "
        "other order, and the script checks that background samples exclude the target and lie on the step grid.",
        "Resolution: the masker processes at the data's native size and returns native-size masks; every prediction is checked against "
        "the GT shape and bool dtype.",
        "Sampled vs all frames: grid step5 evaluates frames 0, 5, 10, ... (every 5th frame, the default masker grid; used for all images and "
        "the worst-frame analysis). Grid step1 evaluates every frame. The grid also sets the masker's background sample grid, so the "
        f"two grids are separate masker configurations. Primary grid: {primary}.",
        "Empty GT frames: IoU and F1 are 1.0 when GT and prediction are both empty (IoU 0 if the prediction has any pixel); precision is "
        "undefined for an empty prediction; recall and FNR are undefined for an empty GT; FPR is always defined. Undefined values are "
        "excluded from frame means and shown as n/a.",
        "Aggregation: pooled (counts summed first) is kept separate from frame means and from the scenario mean.",
        "The GT mask is every pixel the silhouette touches, including its anti-aliased border; the production masker dilates by 5 px, so "
        "near-boundary false positives are expected.",
        "Timing: single run, wall clock, including frame-reader PNG decoding of the background samples.",
    ]
    summary = {
        "protocol": {"notes": notes, "settings": {
            "data": str(args.data), "scenarios": ", ".join(scenarios), "grids": ", ".join(grids), "primary grid": primary,
            "P1 settings": json.dumps(clean(settings["P1"])), "P2 settings": json.dumps(clean(settings["P2"])),
            "boundary band (px)": args.band, "contamination threshold": CONTAMINATION_THRESHOLD,
            "board-edit difference threshold": EDIT_DIFF_THRESHOLD}},
        "datasets": datasets_info, "grids": summary_grids, "worst_frames": worst,
        "paired": {g: paired_comparison([r for r in all_rows if r["grid"] == g], scenarios) for g in grids},
    }
    summary["implications"] = make_implications(summary, scenarios, primary)
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=2) + "\n")

    write_csv(out / "frame_metrics.csv", ROW_FIELDS, all_rows)
    summary_rows, phase_rows = [], []
    for grid in grids:
        for preset in PRESETS:
            block = summary_grids[grid][preset]
            for name, s in [*block["scenarios"].items(), ("ALL", block["overall"])]:
                summary_rows.append({
                    "grid": grid, "preset": preset, "scenario": name, "frames": s["n_frames"], "gt_empty_frames": s["n_gt_empty"],
                    **{f"pooled_{k}": s["pooled"][k] for k in mm.METRICS},
                    **{f"frame_mean_{k}": s["frame_mean_gt_nonempty"][k] for k in mm.METRICS},
                    **{f"frame_mean_all_{k}": v for k, v in s["frame_mean_all"].items()},
                    **{f"timing_{k}": v for k, v in s["timing"].items() if k != "frames"},
                    **{f"share_{k}": v for k, v in s["errors"]["shares"].items()}, **s["counts"],
                })
            for name, s in block["phases"].items():
                phase_rows.append({"grid": grid, "preset": preset, "scenario_phase": name, "frames": s["n_frames"],
                                   "gt_empty_frames": s["n_gt_empty"], **{f"pooled_{k}": s["pooled"][k] for k in mm.METRICS},
                                   **s["counts"]})
    write_csv(out / "scenario_summary.csv", list(summary_rows[0]), summary_rows)
    write_csv(out / "phase_summary.csv", list(phase_rows[0]), phase_rows)
    print(f"report: {write_report(out, summary, worst, scenarios, primary)}")


if __name__ == "__main__":
    main()
