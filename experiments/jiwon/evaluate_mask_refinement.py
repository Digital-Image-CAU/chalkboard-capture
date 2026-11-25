"""Paired, step-5 P3 experiment on the saved V1/V2 fixtures (no GT in the detector)."""

import argparse
import tracemalloc
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_synthetic_masks as ev
import synthetic_mask_metrics as mm
from chalkboard_capture import io
from chalkboard_capture.video.mask import OfflineInstructorMasker


def evaluate(path, out):
    data = ev.ScenarioData(path)
    seq = data.seq
    step = 5
    indices = range(0, seq.frame_count, step)
    rows, summaries = [], []
    panels = {}
    final_start = seq.metadata["board_segments"][-1]["first_frame"]
    last_visible = max((i for i in range(seq.frame_count) if data.meta[i]["instructor_visible"]), default=-1)
    for preset in ("P1", "P2", "P3"):
        reader = ev.TimedReader(seq.frame_reader)
        masker = OfflineInstructorMasker(reader, fps=seq.fps, frame_count=seq.frame_count,
                                        processing_size=data.shape[::-1], step=step, preset=preset)
        proxy = mm.AccumulationProxy(data.shape)
        run = longest = written_fp = written_px = departure_fp = 0
        series = []
        for i in indices:
            frame = seq.frame(i)
            start = perf_counter()
            pred = masker.mask_frame(i, frame)
            seconds = perf_counter() - start
            gt = data.gt[i]
            counts = mm.confusion(gt, pred)
            run = run + 1 if gt.any() and not counts["tp"] else 0
            longest = max(longest, run)
            departure_fp += counts["fp"] if i > last_visible else 0
            # Visible content added since the initial board, not a dilated edit
            # neighborhood. V1 chalk is brighter than its board; exclude erasure.
            current = data.board_state(data.meta[i]["board_state"])
            writing = ~gt & (np.max(current - data.board_state(0), axis=2) > 0.05)
            written_fp += np.count_nonzero(writing & pred)
            written_px += np.count_nonzero(writing)
            if i >= final_start:
                diff = np.max(np.abs(frame - data.clean_frame(i)), axis=2)
                proxy.update(gt, pred, diff)
            series.append(dict(scenario=data.name, preset=preset, index=i, phase=data.meta[i]["phase"],
                               **counts, seconds=seconds, written_fp=np.count_nonzero(writing & pred)))
            if i in (indices[len(indices)//6], indices[len(indices)//2],
                     indices[4*len(indices)//5], indices[-1]):
                panel = panels.setdefault(i, [ev.thumbnail(frame, 160), ev.thumbnail(ev.mask_rgb(gt), 160)])
                panel.append(ev.thumbnail(ev.error_overlay(frame, gt, pred), 160))
        rows.extend(series)
        pooled = {k: sum(r[k] for r in series) for k in ev.COUNT_KEYS}
        stationary = [r for r in series if r["phase"] == "stationary"]
        moving = [r for r in series if r["phase"] in ("moving", "enter", "leaving")]
        def subset(group, metric):
            return mm.metrics_from_counts({k: sum(r[k] for r in group) for k in ev.COUNT_KEYS})[metric] if group else None
        state = masker._board_state  # Diagnostic only; includes the retained anchor even if still cached.
        summaries.append(dict(scenario=data.name, preset=preset, source=str(path), step=step,
                              evaluated_frames=len(series), fps=seq.fps, width=seq.width, height=seq.height,
                              **pooled, **mm.metrics_from_counts(pooled),
                              stationary_recall=subset(stationary, "recall"), moving_iou=subset(moving, "iou"),
                              longest_failure_s=min(seq.frame_count, longest*step)/seq.fps,
                              departure_frames=sum(i > last_visible for i in indices), departure_fp=departure_fp,
                              written_fp=written_fp, written_pixels=written_px, **proxy.summary(),
                              mean_ms=1000*np.mean([r["seconds"] for r in series]),
                              p95_ms=1000*np.percentile([r["seconds"] for r in series], 95),
                              reader_s=reader.seconds, reader_calls=reader.calls,
                              board_state_bytes=sum(a.nbytes for a in state) if state else 0))
    io.write_image(out / "comparison.png", np.concatenate([np.concatenate(panels[i], axis=1)
                                                          for i in sorted(panels)], axis=0))
    ev.write_csv(out / "frame_metrics.csv", rows[0].keys(), rows)
    ev.write_csv(out / "summary.csv", summaries[0].keys(), summaries)


def memory_probe(path, out):
    """Isolated from the timed pass: peak traced allocations, not process RSS."""
    seq = ev.sl.load_sequence(path)
    rows = []
    for preset in ("P1", "P2", "P3"):
        masker = OfflineInstructorMasker(seq.frame_reader, fps=seq.fps, frame_count=seq.frame_count,
                                        processing_size=(seq.width, seq.height), preset=preset)
        tracemalloc.start()
        try:
            for i in range(0, min(60, seq.frame_count), 5):
                masker.mask_frame(i, seq.frame(i))
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        rows.append(dict(preset=preset, source=str(path), retained_bytes=retained, peak_bytes=peak))
    ev.write_csv(out / "memory.csv", rows[0].keys(), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/mask_refinement"))
    parser.add_argument("--memory-only", action="store_true", help="profile the first 12 step-5 calls")
    args = parser.parse_args()
    for path in args.datasets:
        out = args.output / path.name
        out.mkdir(parents=True, exist_ok=False)
        if args.memory_only:
            memory_probe(path, out)
        else:
            evaluate(path, out)
        print(out, flush=True)


if __name__ == "__main__":
    main()
