"""Compare three temporal background policies without modifying production code.

A/B reproduce InstructorMasker sampling, warmup, and post-mask cache updates.
Only representative frames are cleaned; skipped cleanup cannot affect background
or previous-frame state. All methods use the public clean_mask parameters.
Each method runs once in a fresh process for separate peak-RSS measurements.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import asdict
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.core import morphology
from chalkboard_capture.video.mask import clean_mask, difference_mask, median_background


SETTINGS = {"A": (10, 3), "B": (15, 6)}
CLEANUP = dict(open_size=3, close_size=9, min_area_ratio=0.01, dilate_size=5)
EARLY = [0, 140, 155, 215, 260, 275, 295]
COMMON = [425, 450, 500, 600, 750, 900, 1050, 1200, 1350, 1500, 1555]
REPRESENTATIVES = EARLY + COMMON


def read_small(path, index):
    frames = io.iter_frames(path, start=index, stop=index + 1)
    try:
        actual, frame = next(frames)
        if actual != index:
            raise RuntimeError("Unexpected source frame index")
        return frame[::3, ::3].copy()
    finally:
        frames.close()


def stats(values):
    return dict(count=len(values), mean=float(np.mean(values)), min=float(np.min(values)),
                max=float(np.max(values)), total=float(np.sum(values))) if values else None


def overlay(frame, mask):
    result = frame.copy()
    result[mask] = 0.55 * result[mask] + np.array([0.45, 0, 0], np.float32)
    return result


def rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def worker(args):
    name = args.worker
    info = io.video_info(args.input)
    if (info.width, info.height) != (1920, 1080) or info.frame_count <= max(REPRESENTATIVES):
        raise ValueError("Expected 1920x1080 video with all selected frame indices in range")
    output = args.output / name
    output.mkdir(parents=True, exist_ok=True)
    rows, updates = [], []
    started = perf_counter()
    c_build_seconds = None
    background = None
    sample_indices = []
    ready = None
    if name == "C":
        sample_indices = np.rint(np.linspace(0, info.frame_count - 1, 30)).astype(int).tolist()
        start = perf_counter()
        samples = [read_small(args.input, index) for index in sample_indices]
        median_start = perf_counter()
        background = median_background(np.stack(samples, axis=0))
        updates.append(dict(source_frame=None, median_stack_seconds=perf_counter() - median_start))
        c_build_seconds = perf_counter() - start
        io.write_image(output / "fixed_background.png", background)
        del samples
        source = ((index, read_small(args.input, index)) for index in REPRESENTATIVES)
        window = interval = None
        print(f"C fixed background: {c_build_seconds:.3f}s, 30 samples", flush=True)
    else:
        window, interval = SETTINGS[name]
        samples = deque(maxlen=window)
        indices = deque(maxlen=window)
        # Decode 5-frame inputs; expensive cleanup is restricted to representatives.
        source = ((index, original[::3, ::3].copy())
                  for index, original in io.iter_frames(args.input, step=5))
    previous = None
    logical_inputs = 0
    try:
        for index, frame in source:
            logical_inputs += 1
            if name == "C":
                previous = read_small(args.input, index - 5) if index >= 5 else None
            if index in REPRESENTATIVES:
                normal = background is not None
                start = perf_counter()
                frame_diff = (difference_mask(frame, previous, 0.12) if previous is not None
                              else np.zeros(frame.shape[:2], bool))
                if normal:
                    bg_diff = difference_mask(frame, background, 0.12)
                    raw = bg_diff | frame_diff
                    final = clean_mask(raw, **CLEANUP)
                else:
                    raw = bg_diff = np.zeros(frame.shape[:2], bool)
                    final = np.ones(frame.shape[:2], bool)
                mask_seconds = perf_counter() - start
                # Diagnostic only, excluded from mask_seconds. This exposes thin
                # stroke removal without changing the production cleanup chain.
                opened = morphology.opening(raw, CLEANUP["open_size"]) if normal else None
                row = dict(method=name, source_frame=index, time_s=index / info.fps,
                           comparison_group="common_ready" if index in COMMON else "early",
                           phase="normal" if normal else "warmup_all_true",
                           mask_seconds=mask_seconds, final_area_ratio=float(final.mean()),
                           raw_area_ratio=float(raw.mean()) if normal else None,
                           opening_area_ratio=float(opened.mean()) if normal else None,
                           background_sample_indices=list(sample_indices) if normal else [],
                           background_sample_start_s=sample_indices[0] / info.fps if normal else None,
                           background_sample_end_s=sample_indices[-1] / info.fps if normal else None,
                           background_sample_span_s=(sample_indices[-1] - sample_indices[0]) / info.fps if normal else None)
                folder = output / f"f{index:04d}"
                io.write_image(folder / "input.png", frame)
                io.write_image(folder / "background.png", background if normal else np.zeros_like(frame))
                io.write_image(folder / "raw.png", raw)
                io.write_image(folder / "background_difference.png", bg_diff)
                io.write_image(folder / "frame_difference.png", frame_diff)
                io.write_image(folder / "mask.png", final)
                io.write_image(folder / "overlay.png", overlay(frame, final))
                if normal:
                    io.write_image(folder / "opened.png", opened)
                    io.write_image(folder / "removed_by_opening.png", raw & ~opened)
                rows.append(row)
                print(f"{name} f{index:04d} {row['phase']} area={row['final_area_ratio']:.4f} "
                      f"mask={mask_seconds:.3f}s span={row['background_sample_span_s']}", flush=True)
            if name != "C":
                # Mask first, then sample: current frame is never in its own B.
                if (index // 5) % interval == 0:
                    samples.append(frame)
                    indices.append(index)
                    if len(samples) == window:
                        start = perf_counter()
                        background = median_background(np.stack(samples, axis=0))
                        updates.append(dict(source_frame=index, median_stack_seconds=perf_counter() - start))
                        sample_indices = list(indices)
                        if ready is None:
                            ready = dict(source_frame=index, time_s=index / info.fps,
                                         first_normal_frame=index + 5,
                                         first_normal_time_s=(index + 5) / info.fps)
                previous = frame
    finally:
        source.close()
    elapsed = perf_counter() - started
    assert len(rows) == len(REPRESENTATIVES)
    assert all(row["phase"] == "normal" for row in rows if row["source_frame"] in COMMON)
    summary = dict(method=name, video=asdict(info), resolution=[640, 360], threshold=0.12,
                   cleanup=CLEANUP, window=window, sample_every=interval, input_step=5,
                   representative_count=len(rows), common_ready_frames=COMMON,
                   readiness=ready, offline_full_clip=(name == "C"), logical_inputs=logical_inputs,
                   c_background_build_including_reads_seconds=c_build_seconds,
                   c_sample_indices=sample_indices if name == "C" else None,
                   background_updates=updates,
                   background_median_stack_seconds=stats([u["median_stack_seconds"] for u in updates]),
                   common_mask_seconds=stats([r["mask_seconds"] for r in rows if r["source_frame"] in COMMON]),
                   common_area_ratio=stats([r["final_area_ratio"] for r in rows if r["source_frame"] in COMMON]),
                   worker_wall_seconds=elapsed, peak_process_rss_bytes=rss_bytes(),
                   timing_scope="mask=frame/background differences+cleanup only; update=stack+median; wall also includes decoding and PNG I/O",
                   memory_scope="fresh process peak RSS including decoder and image writes; not isolated algorithm allocation")
    write_json(output / "rows.json", rows)
    write_json(output / "summary.json", summary)


def main():
    global EARLY, COMMON, REPRESENTATIVES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/stage3/accessmath/clips/clipA_static_board.mp4"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/mask/clipA_background_comparison"))
    parser.add_argument("--worker", choices=["A", "B", "C"])
    parser.add_argument("--representatives", type=int, nargs="+",
                        help="Source indices on the 5-frame input grid; defaults to clipA selection")
    args = parser.parse_args()
    if args.representatives is not None:
        REPRESENTATIVES = sorted(set(args.representatives))
        if any(index < 0 or index % 5 for index in REPRESENTATIVES):
            parser.error("representative indices must be nonnegative multiples of 5")
        first_common = ((SETTINGS["B"][0] - 1) * SETTINGS["B"][1] + 1) * 5
        EARLY = [i for i in REPRESENTATIVES if i < first_common]
        COMMON = [i for i in REPRESENTATIVES if i >= first_common]
        if not EARLY or not COMMON:
            parser.error("select both early and common-ready representatives")
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    summaries, rows = {}, []
    for method in ("A", "B", "C"):
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--input", str(args.input.resolve()), "--output", str(args.output.resolve()),
                        "--worker", method, "--representatives", *map(str, REPRESENTATIVES)], check=True)
        summaries[method] = json.loads((args.output / method / "summary.json").read_text())
        rows.extend(json.loads((args.output / method / "rows.json").read_text()))
    lookup = {(r["method"], r["source_frame"]): r for r in rows}
    sheets = {"early": [], "common_ready": []}
    for index in REPRESENTATIVES:
        folder = args.output / f"f{index:04d}"
        original = io.read_image(args.output / "A" / f"f{index:04d}" / "input.png")
        io.write_image(folder / "input.png", original)
        panel_rows = []
        for label, first in [("background", original), ("raw", io.read_image(args.output / "C" / f"f{index:04d}" / "frame_difference.png")),
                             ("mask", original), ("overlay", original)]:
            panels = [first]
            for method in ("A", "B", "C"):
                img = io.read_image(args.output / method / f"f{index:04d}" / f"{label}.png")
                panels.append(img)
            panel_rows.append(np.concatenate(panels, axis=1))
            if label == "overlay":
                thumb = np.concatenate([p[::2, ::2] for p in panels], axis=1)
                sheets["common_ready" if index in COMMON else "early"].append(thumb)
        io.write_image(folder / "comparison.png", np.concatenate(panel_rows, axis=0))
    for group, thumbnails in sheets.items():
        io.write_image(args.output / f"contact_{group}.png", np.concatenate(thumbnails, axis=0))
    io.write_image(args.output / "contact_all.png", np.concatenate(sheets["early"] + sheets["common_ready"], axis=0))
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["source_frame"], r["method"])):
            writer.writerow({**row, "background_sample_indices": json.dumps(row["background_sample_indices"])})
    summary = dict(input=str(args.input.resolve()), methods=summaries,
                   total_wall_seconds=perf_counter() - start,
                   representatives=REPRESENTATIVES, early_frames=EARLY, common_ready_frames=COMMON,
                   caveats=["No instructor ground truth; mask areas are not accuracy.",
                            "A/B use same background/state policy as InstructorMasker but experimental cleanup 3/9/.01/5.",
                            "Only representatives are cleaned; A/B background history includes every scheduled sample.",
                            "C uses future frames; not an online method. NumPy decimation may alias thin strokes.",
                            "Worker wall times differ in sampling work; use common_mask_seconds for per-frame cost."])
    write_json(args.output / "summary.json", summary)
    info = summaries["A"]["video"]
    clip_name = args.input.stem
    html = [f"<!doctype html><meta charset='utf-8'><title>{clip_name} background comparison</title>",
            "<style>body{font-family:sans-serif;max-width:1500px;margin:25px auto}img{max-width:100%}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}</style>",
            f"<h1>{clip_name}: background time-span comparison</h1>",
            "<p>A: 10x3, B: 15x6, C: a fixed background from 30 samples across the full clip. "
            "All methods use 640x360, input step=5, threshold=.12, and cleanup 3/9/.01/5. "
            "A/B reproduce the existing class sampling and warmup policies, with shared cleanup functions.</p>",
            "<p>All-True warmup masks through f420, when B becomes ready, are not detections. Black background/raw panels indicate unavailable estimates. "
            "The common ready interval starts at f425. C is an offline method that uses future frames. "
            "No IoU or accuracy was calculated because instructor masks are not annotated.</p>",
            "<p>Contact-sheet columns: input / A / B / C. Rows: representative frames in time order. "
            "Individual comparisons: row 1, input and A/B/C backgrounds; row 2, frame difference and A/B/C raw masks; "
            "row 3, input and A/B/C masks; row 4, input and A/B/C overlays.</p>",
            "<p>opened.png and removed_by_opening.png in each method/frame folder show "
            "the mask immediately after opening and the pixels removed by opening.</p>",
            "<p><a href='observations.md'>Visual observations and conclusions</a> · <a href='metrics.csv'>Per-frame measurements</a> · <a href='summary.json'>Run summary</a></p>",
            "<table><tr><th>Method</th><th>Mean mask time in common interval</th><th>Mean mask area in common interval</th><th>Worker peak RSS</th></tr>"]
    for name, s in summaries.items():
        html.append(f"<tr><td>{name}</td><td>{s['common_mask_seconds']['mean']:.3f}s</td>"
                    f"<td>{s['common_area_ratio']['mean']:.2%}</td><td>{s['peak_process_rss_bytes']/2**20:.1f}MiB</td></tr>")
    html.extend(["</table><h2>Early interval: distinguish A/B warmup states</h2><img src='contact_early.png'>",
                 "<h2>Common interval: A/B both ready</h2><img src='contact_common_ready.png'>"])
    for index in REPRESENTATIVES:
        labels = []
        for method in ("A", "B", "C"):
            r = lookup[(method, index)]
            span = (f"{r['background_sample_start_s']:.3f}~{r['background_sample_end_s']:.3f}s "
                    f"(span {r['background_sample_span_s']:.3f}s)" if r["phase"] == "normal" else "not ready / all True")
            labels.append(f"{method}: {span}; area {r['final_area_ratio']:.2%}")
        html.extend([f"<h2>f{index} / {index/info['fps']:.3f}s</h2><p>{'<br>'.join(labels)}</p>",
                     f"<img src='f{index:04d}/comparison.png'>"])
    (args.output / "report.html").write_text("\n".join(html), encoding="utf-8")
    print(json.dumps({"wall_seconds": summary["total_wall_seconds"], "methods": {
        k: {key: v[key] for key in ["worker_wall_seconds", "common_mask_seconds", "common_area_ratio", "peak_process_rss_bytes", "readiness"]}
        for k, v in summaries.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
