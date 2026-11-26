"""Bounded clipA experiment; run directly, never through the Stage 3 pipeline.

Production InstructorMasker has no cleanup configuration parameter. Its output
is retained unchanged; a separately computed scaled cleanup is diagnostic only.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from html import escape
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.video.mask import InstructorMasker, clean_mask, difference_mask


SCALED_CLEANUP = dict(open_size=3, close_size=9, min_area_ratio=0.01, dilate_size=5)
REPRESENTATIVES = {1, 28, *range(29, 60, 3), 60}
PANEL_NAMES = [
    "input_640", "background_used", "raw_difference",
    "final_default", "overlay_default", "scaled_cleanup",
    "overlay_scaled", "background_difference", "frame_difference",
]


def rgb(mask):
    return np.repeat(mask[..., None], 3, axis=2).astype(np.float32)


def overlay(frame, mask):
    result = frame.copy()
    result[mask] = 0.55 * result[mask] + np.array([0.45, 0, 0], np.float32)
    return result


def stats(values):
    return {"count": len(values), "mean": float(np.mean(values)),
            "min": float(np.min(values)), "max": float(np.max(values))} if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/stage3/accessmath/clips/clipA_static_board.mp4"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/mask/clipA"))
    args = parser.parse_args()
    info = io.video_info(args.input)
    if (info.width, info.height) != (1920, 1080):
        raise ValueError("This experiment expects 1920x1080 for exact 3:1 NumPy subsampling")
    args.output.mkdir(parents=True, exist_ok=True)
    masker = InstructorMasker(window=10, sample_every=3, threshold=0.12)
    rows, representatives, default_thumbs, scaled_thumbs = [], [], [], []
    ready_event = first_normal = None
    total_start = perf_counter()
    # stop is exclusive: yields indices 0, 5, ..., 295, at most 60 inputs.
    frames = io.iter_frames(args.input, step=5, start=0, stop=300)
    try:
        for call in range(1, 61):
            read_start = perf_counter()
            try:
                index, original = next(frames)
            except StopIteration:
                break
            # Exact integer decimation, no external resize algorithm. It may
            # alias thin chalk strokes; this is recorded as an experiment limit.
            frame = original[::3, ::3].copy()
            decode_resize_seconds = perf_counter() - read_start
            previous, background = masker._prev, masker._background
            normal = background is not None
            start = perf_counter()
            final = masker(frame)
            masker_seconds = perf_counter() - start
            updated = masker._background is not background
            event = dict(call=call, source_frame=index, time_s=index / info.fps)
            if ready_event is None and masker._background is not None:
                ready_event = event
            if normal and first_normal is None:
                first_normal = event
            diagnostic_start = perf_counter()
            raw = bg_diff = frame_diff = None
            if normal:
                # References captured BEFORE __call__: exactly its comparison
                # background, not the newly updated background on sample calls.
                bg_diff = difference_mask(frame, background, masker.threshold)
                frame_diff = difference_mask(frame, previous, masker.threshold)
                raw = bg_diff | frame_diff
            row = dict(**event, phase="normal" if normal else "warmup_all_true",
                       buffer_size=len(masker._buffer), background_updated=updated,
                       masker_seconds=masker_seconds, decode_resize_seconds=decode_resize_seconds,
                       final_area_ratio=float(final.mean()),
                       raw_area_ratio=float(raw.mean()) if normal else None,
                       scaled_area_ratio=None)
            if call in REPRESENTATIVES:
                folder = args.output / f"{row['phase']}_call{call:03d}_f{index:04d}"
                # Warmup has no raw difference/background used. Black panels
                # below are explicitly placeholders, never estimated backgrounds.
                zeros = np.zeros(frame.shape[:2], dtype=bool)
                scaled = clean_mask(raw, **SCALED_CLEANUP) if normal else final.copy()
                row["scaled_area_ratio"] = float(scaled.mean())
                images = [frame, background if normal else np.zeros_like(frame),
                          rgb(raw if normal else zeros), rgb(final), overlay(frame, final),
                          rgb(scaled), overlay(frame, scaled),
                          rgb(bg_diff if normal else zeros), rgb(frame_diff if normal else zeros)]
                collage = np.concatenate([
                    np.concatenate(images[offset:offset + 3], axis=1)
                    for offset in (0, 3, 6)
                ], axis=0)
                # Separate diagnostics from PNG encoding/disk I/O time.
                row["diagnostic_seconds"] = perf_counter() - diagnostic_start
                save_start = perf_counter()
                io.write_image(folder / "source_1080.png", original)
                for name, img in zip(PANEL_NAMES, images):
                    io.write_image(folder / f"{name}.png", img)
                io.write_image(folder / "comparison.png", collage)
                if masker._background is not None:
                    io.write_image(folder / "background_cached_after_call.png", masker._background)
                row["save_seconds"] = perf_counter() - save_start
                representatives.append(dict(**event, phase=row["phase"], folder=folder.name))
                if normal:
                    default_thumbs.append(images[4][::2, ::2].copy())
                    scaled_thumbs.append(images[6][::2, ::2].copy())
            else:
                row["diagnostic_seconds"] = perf_counter() - diagnostic_start
                row["save_seconds"] = 0.0
            rows.append(row)
            print(f"call={call:02d} frame={index:03d} {row['phase']} "
                  f"mask={row['final_area_ratio']:.3f} update={updated} time={masker_seconds:.3f}s", flush=True)
    finally:
        frames.close()
    if len(default_thumbs) < 10:
        raise RuntimeError("Fewer than 10 normal representative frames; experiment incomplete")
    for name, thumbnails in [("contact_default", default_thumbs), ("contact_scaled", scaled_thumbs)]:
        sheet = np.concatenate([np.concatenate(thumbnails[i:i + 4], axis=1)
                                for i in range(0, len(thumbnails), 4)], axis=0)
        io.write_image(args.output / f"{name}.png", sheet)
    total_seconds = perf_counter() - total_start
    normal_rows = [r for r in rows if r["phase"] == "normal"]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak if sys.platform == "darwin" else peak * 1024)
    summary = dict(
        input=str(args.input.resolve()), video={**asdict(info), "duration_s": info.frame_count / info.fps},
        settings=dict(step=5, resize="NumPy [::3, ::3] decimation, 640x360", max_inputs=60,
                      window=10, sample_every=3, threshold=0.12,
                      production_cleanup=dict(open_size=5, close_size=25, min_area_ratio=0.01, dilate_size=15),
                      diagnostic_scaled_cleanup=SCALED_CLEANUP),
        processed=len(rows), normal_inputs=len(normal_rows), representatives=representatives,
        background_ready=ready_event, first_normal=first_normal,
        timing_scope="wall excludes summary/report writing; masker excludes decode/resize, diagnostics, PNG writes",
        total_wall_seconds=total_seconds, wall_seconds_per_input=total_seconds / len(rows),
        masker_total_seconds=sum(r["masker_seconds"] for r in rows),
        masker_all_seconds=stats([r["masker_seconds"] for r in rows]),
        masker_normal_seconds=stats([r["masker_seconds"] for r in normal_rows]),
        masker_background_update_call_seconds=stats([r["masker_seconds"] for r in rows if r["background_updated"]]),
        masker_normal_no_update_seconds=stats([r["masker_seconds"] for r in normal_rows if not r["background_updated"]]),
        raw_normal_area_ratio=stats([r["raw_area_ratio"] for r in normal_rows]),
        final_normal_area_ratio=stats([r["final_area_ratio"] for r in normal_rows]),
        scaled_representative_area_ratio=stats([r["scaled_area_ratio"] for r in normal_rows if r["scaled_area_ratio"] is not None]),
        peak_process_rss_bytes=peak_bytes,
        memory_scope="process high-water RSS including decoder, diagnostics, and image writes; not isolated masker memory",
        accuracy="No instructor ground truth; areas are descriptive, not accuracy or IoU.",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    legend = " / ".join(PANEL_NAMES[:3]) + "<br>" + " / ".join(PANEL_NAMES[3:6]) + "<br>" + " / ".join(PANEL_NAMES[6:])
    parts = ["<!doctype html><meta charset='utf-8'><title>clipA mask experiment</title>",
             "<style>body{font-family:sans-serif;max-width:1400px;margin:30px auto}img{max-width:100%}</style>",
             "<h1>clipA: initial instructor-mask experiment</h1>",
             "<p>The production mask uses default cleanup 5/25/0.01/15. Only the separate diagnostic uses 3/9/0.01/5. "
             "Kernel lengths were reduced to approximately one third and rounded to odd sizes; the area ratio was retained. "
             "Cleanup cannot be configured through this class interface, so the scaled result is a separate comparison.</p>",
             "<p>During warmup, final is all True. Black background_used/raw_difference/difference panels are "
             "not-ready placeholders, not estimated backgrounds or detections. cached_after_call is used by the next call.</p>",
             f"<p>Panel order in each 3x3 comparison:<br>{legend}</p>",
             "<p>Contact sheets show normal representative frames in time order, four columns from left to right. "
             "Red indicates mask=True, alpha=0.45. No IoU or accuracy was calculated.</p>"]
    for entry in representatives:
        parts.extend([f"<h2>{escape(entry['phase'])} call {entry['call']} / f{entry['source_frame']} / {entry['time_s']:.3f}s</h2>",
                      f"<img src='{entry['folder']}/comparison.png'>"])
    (args.output / "report.html").write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ["processed", "normal_inputs", "background_ready", "first_normal", "total_wall_seconds", "masker_normal_seconds", "peak_process_rss_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
