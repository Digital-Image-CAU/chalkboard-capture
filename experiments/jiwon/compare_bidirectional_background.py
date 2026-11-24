"""Small offline D/E comparison; reuse saved A/B/C, never edit production code.

New D/E background samples lie on the original five-frame input grid, exclude the
target, and are uniform over the valid candidate indices. Boundary E fallback:
use the available side for BOTH E1/E2; if neither side exists, mask all pixels.
PNG sample cache plus bounded RAM LRU avoid retaining the full sample union.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from dataclasses import asdict
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.video.mask import median_background, difference_mask, clean_mask
from compare_background import overlay, stats, write_json, read_small


ROOT = Path("outputs/stage3/mask")
CLIPS = {
    "clipA": ("clipA_static_board.mp4", [0, 140, 215, 260, 425, 600, 750, 1050, 1500, 1555]),
    "clipB": ("clipB_writing.mp4", [0, 140, 450, 600, 750, 1350, 1500, 1950, 2100, 2395]),
}
METHODS = ["A", "B", "C", "D1", "D2", "D3", "E1", "E2"]
CLEANUP = dict(open_size=3, close_size=9, min_area_ratio=0.01, dilate_size=5)


def uniform(indices, maximum):
    if not len(indices):
        return []
    positions = np.rint(np.linspace(0, len(indices) - 1, min(maximum, len(indices)))).astype(int)
    return indices[positions].tolist()


def plan_for(index, grid, fps):
    plans = {}
    for method, radius in [("D1", 5), ("D2", 10), ("D3", 15)]:
        candidates = grid[(grid != index) & (np.abs(grid - index) <= radius * fps)]
        plans[method] = uniform(candidates, 20)
    plans["past"] = uniform(grid[(grid < index) & (grid >= index - 10 * fps)], 10)
    plans["future"] = uniform(grid[(grid > index) & (grid <= index + 10 * fps)], 10)
    assert all(index not in samples for samples in plans.values())
    return plans


class SampleCache:
    def __init__(self, folder, capacity=24):
        self.folder = folder
        self.capacity = capacity
        self.ram = OrderedDict()

    def get(self, index):
        if index not in self.ram:
            self.ram[index] = io.read_image(self.folder / f"f{index:04d}.png")
            if len(self.ram) > self.capacity:
                self.ram.popitem(last=False)
        self.ram.move_to_end(index)
        return self.ram[index]


def describe(indices, fps):
    return dict(indices=indices, count=len(indices), start_s=indices[0] / fps if indices else None,
                end_s=indices[-1] / fps if indices else None,
                span_s=(indices[-1] - indices[0]) / fps if len(indices) > 1 else 0)


def rgb(mask):
    return np.repeat(mask[..., None], 3, axis=2).astype(np.float32)


def grid_image(panels):
    return np.concatenate([np.concatenate(panels[i:i + 3], axis=1) for i in (0, 3, 6)], axis=0)


def worker(clip):
    filename, targets = CLIPS[clip]
    source = Path("data/stage3/accessmath/clips") / filename
    baseline = ROOT / f"{clip}_background_comparison"
    output = ROOT / f"{clip}_bidirectional"
    output.mkdir(parents=True, exist_ok=True)
    info = io.video_info(source)
    assert (info.width, info.height) == (1920, 1080)
    grid = np.arange(0, info.frame_count, 5)
    plans = {i: plan_for(i, grid, info.fps) for i in targets}
    needed = set(targets) | {i - 5 for i in targets if i >= 5}
    for plan in plans.values():
        needed.update(i for indices in plan.values() for i in indices)
    c_indices = json.loads((baseline / "C" / "summary.json").read_text())["c_sample_indices"]
    corrected_c_targets = [i for i in targets if i in c_indices]
    if corrected_c_targets:
        needed.update(c_indices)
    started = perf_counter()
    sample_folder = output / "sample_cache"
    decode_start = perf_counter()
    # Decode the input grid once, but write only the union of required samples.
    # No full-length mask sequence is computed.
    for index, original in io.iter_frames(source, step=5):
        if index in needed:
            io.write_image(sample_folder / f"f{index:04d}.png", original[::3, ::3])
    # Historical global C includes f0 in its samples. Recompute only overlapping
    # targets as leave-one-out so EVERY compared background excludes its target.
    for index in sorted(i for i in needed if i % 5):
        io.write_image(sample_folder / f"f{index:04d}.png", read_small(source, index))
    preparation_seconds = perf_counter() - decode_start
    cache = SampleCache(sample_folder)
    write_json(output / "sample_plan.json", {
        str(i): {name: describe(indices, info.fps) for name, indices in plan.items()}
        for i, plan in plans.items()})
    baseline_rows = {}
    for method in "ABC":
        for row in json.loads((baseline / method / "rows.json").read_text()):
            baseline_rows[(method, row["source_frame"])] = row
    rows, events, contact = [], [], []
    for index in targets:
        frame = cache.get(index)
        folder = output / f"f{index:04d}"
        io.write_image(folder / "input.png", frame)
        overlays, masks, backgrounds = [], [], []
        for method in "ABC":
            old = dict(baseline_rows[(method, index)])
            for name in ["background", "mask", "overlay"]:
                target = folder / f"{method}_{name}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(baseline / method / f"f{index:04d}" / f"{name}.png", target)
            correction = None
            if method == "C" and index in corrected_c_targets:
                for name in ["background", "mask", "overlay"]:
                    shutil.copyfile(folder / f"C_{name}.png", folder / f"C_historical_{name}.png")
                samples = [i for i in c_indices if i != index]
                start = perf_counter()
                frames = [cache.get(i) for i in samples]
                read_seconds = perf_counter() - start
                start = perf_counter()
                bg = median_background(np.stack(frames, axis=0))
                median_seconds = perf_counter() - start
                del frames
                start = perf_counter()
                raw = difference_mask(frame, bg, 0.12)
                if index >= 5:
                    raw |= difference_mask(frame, cache.get(index - 5), 0.12)
                final = clean_mask(raw, **CLEANUP)
                mask_seconds = perf_counter() - start
                for name, image in [("background", bg), ("mask", final), ("overlay", overlay(frame, final))]:
                    io.write_image(folder / f"C_{name}.png", image)
                old.update(phase="normal_offline_leave_one_out", final_area_ratio=float(final.mean()),
                           raw_area_ratio=float(raw.mean()), background_sample_indices=samples)
                correction = dict(median_seconds=median_seconds, background_io_seconds=read_seconds,
                                  combine_clean_seconds=mask_seconds, historical_mask_seconds=None,
                                  boundary_policy="C leave-one-out correction", shared_background_id="C leave-one-out")
            overlays.append(io.read_image(folder / f"{method}_overlay.png"))
            masks.append(io.read_image(folder / f"{method}_mask.png"))
            backgrounds.append(io.read_image(folder / f"{method}_background.png"))
            row = dict(clip=clip, frame=index, time_s=index / info.fps, method=method,
                             phase=old["phase"], final_area_ratio=old["final_area_ratio"],
                             raw_area_ratio=old["raw_area_ratio"], median_seconds=None,
                             background_io_seconds=None, background_difference_seconds=None,
                             combine_clean_seconds=None, previous_difference_seconds=None,
                             historical_mask_seconds=old["mask_seconds"],
                             sample_count=len(old["background_sample_indices"]),
                             sample_groups_json=json.dumps(dict(background=old["background_sample_indices"])),
                             boundary_policy="historical baseline", shared_background_id="")
            if correction:
                row.update(correction)
            rows.append(row)
        previous = cache.get(index - 5) if index >= 5 else None
        previous_start = perf_counter()
        frame_diff = (difference_mask(frame, previous, 0.12) if previous is not None
                      else np.zeros(frame.shape[:2], bool))
        previous_seconds = perf_counter() - previous_start
        io.write_image(folder / "frame_difference.png", frame_diff)
        # Per-target memoization reuses any identical D/E sample sets. E1/E2
        # always share both medians and both background differences.
        medians = {}

        def background(indices):
            key = tuple(indices)
            if not key:
                return None
            if key not in medians:
                start = perf_counter()
                frames = [cache.get(i) for i in indices]
                read_seconds = perf_counter() - start
                start = perf_counter()
                bg = median_background(np.stack(frames, axis=0))
                seconds = perf_counter() - start
                medians[key] = (bg, seconds, read_seconds)
                events.append(dict(frame=index, samples=indices, median_seconds=seconds,
                                   background_io_seconds=read_seconds))
            return medians[key]

        for method in ("D1", "D2", "D3"):
            indices = plans[index][method]
            bg, median_seconds, read_seconds = background(indices)
            start = perf_counter()
            changed = difference_mask(frame, bg, 0.12)
            difference_seconds = perf_counter() - start
            start = perf_counter()
            raw = changed | frame_diff
            final = clean_mask(raw, **CLEANUP)
            combine_seconds = perf_counter() - start
            over = overlay(frame, final)
            for name, image in [("background", bg), ("raw", raw), ("mask", final), ("overlay", over)]:
                io.write_image(folder / f"{method}_{name}.png", image)
            rows.append(dict(clip=clip, frame=index, time_s=index / info.fps, method=method,
                             phase="normal_offline", final_area_ratio=float(final.mean()), raw_area_ratio=float(raw.mean()),
                             median_seconds=median_seconds, background_io_seconds=read_seconds,
                             background_difference_seconds=difference_seconds, combine_clean_seconds=combine_seconds,
                             previous_difference_seconds=previous_seconds, historical_mask_seconds=None,
                             sample_count=len(indices), sample_groups_json=json.dumps(dict(background=indices)),
                             boundary_policy="clipped valid input grid", shared_background_id=f"{index}:{method}"))
            masks.append(rgb(final))
            overlays.append(over)
            backgrounds.append(bg)
        past, future = background(plans[index]["past"]), background(plans[index]["future"])
        side_diffs = []
        split_seconds = 0.0
        for name, item in [("past", past), ("future", future)]:
            if item is not None:
                split_start = perf_counter()
                changed = difference_mask(frame, item[0], 0.12)
                split_seconds += perf_counter() - split_start
                side_diffs.append(changed)
                io.write_image(folder / f"E_{name}_background.png", item[0])
                io.write_image(folder / f"E_{name}_difference.png", changed)
            else:
                io.write_image(folder / f"E_{name}_background.png", np.zeros_like(frame))
        policy = "both_sides" if len(side_diffs) == 2 else "available_side" if side_diffs else "all_true"
        shared_median_seconds = sum(item[1] for item in [past, future] if item is not None)
        shared_read_seconds = sum(item[2] for item in [past, future] if item is not None)
        for method in ("E1", "E2"):
            start = perf_counter()
            if len(side_diffs) == 2:
                changed = side_diffs[0] | side_diffs[1] if method == "E1" else side_diffs[0] & side_diffs[1]
            else:
                changed = side_diffs[0] if side_diffs else np.ones(frame.shape[:2], bool)
            raw = changed | frame_diff
            final = clean_mask(raw, **CLEANUP)
            combine_seconds = perf_counter() - start
            over = overlay(frame, final)
            for name, image in [("raw", raw), ("mask", final), ("overlay", over)]:
                io.write_image(folder / f"{method}_{name}.png", image)
            rows.append(dict(clip=clip, frame=index, time_s=index / info.fps, method=method,
                             phase="normal_offline", final_area_ratio=float(final.mean()), raw_area_ratio=float(raw.mean()),
                             median_seconds=shared_median_seconds, background_io_seconds=shared_read_seconds,
                             background_difference_seconds=split_seconds, combine_clean_seconds=combine_seconds,
                             previous_difference_seconds=previous_seconds, historical_mask_seconds=None,
                             sample_count=len(plans[index]["past"]) + len(plans[index]["future"]),
                             sample_groups_json=json.dumps(dict(past=plans[index]["past"], future=plans[index]["future"])),
                             boundary_policy=policy, shared_background_id=f"{index}:E"))
            masks.append(rgb(final))
            overlays.append(over)
        # Background panel order: input, A/B/C, D1/D2/D3, E past/E future.
        backgrounds.extend([past[0] if past else np.zeros_like(frame), future[0] if future else np.zeros_like(frame)])
        io.write_image(folder / "backgrounds.png", grid_image([frame] + backgrounds))
        io.write_image(folder / "masks.png", grid_image([frame] + masks))
        io.write_image(folder / "comparison.png", grid_image([frame] + overlays))
        contact.append(np.concatenate([frame[::4, ::4]] + [a[::4, ::4] for a in overlays], axis=1))
        values = {r["method"]: round(r["final_area_ratio"], 4) for r in rows if r["frame"] == index}
        print(f"{clip} f{index}: {values}", flush=True)
    io.write_image(output / "contact_all.png", np.concatenate(contact, axis=0))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "background_events.json", events)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = dict(clip=clip, source=str(source.resolve()), video=asdict(info), representatives=targets,
                   settings=dict(resolution=[640, 360], threshold=0.12, input_step=5, cleanup=CLEANUP,
                                 D_radii_seconds=[5, 10, 15], D_max_samples=20, E_radius_seconds=10, E_max_per_side=10,
                                 sample_grid="original indices 0,5,...; current excluded", ram_cache_capacity=24),
                   unique_sample_frames=len(needed), sample_preparation_seconds=preparation_seconds,
                   C_leave_one_out_targets=corrected_c_targets,
                   worker_wall_seconds=perf_counter() - started,
                   peak_process_rss_bytes=int(peak if sys.platform == "darwin" else peak * 1024),
                   method_stats={m: dict(combine_clean_seconds=stats([r["combine_clean_seconds"] for r in rows if r["method"] == m]),
                                         median_seconds=stats([r["median_seconds"] for r in rows if r["method"] == m]),
                                         area_ratio=stats([r["final_area_ratio"] for r in rows if r["method"] == m]))
                                 for m in ["D1", "D2", "D3", "E1", "E2"]},
                   caveats=["A/B/C are historical except explicitly marked C leave-one-out corrections; warmup all-True is not normal detection.",
                            "E median and side-difference cost is shared, attributed to both E rows; do not double-count.",
                            "Per-clip RSS includes cache, all variants, decoder and image writing; not per-method RSS.",
                            "No ground truth or accuracy/IoU. Decimation may alias strokes."])
    write_json(output / "summary.json", summary)
    headings = "Input / A / B / C / D1 / D2 / D3 / E1 / E2"
    html = [f"<!doctype html><meta charset='utf-8'><title>{clip} D/E comparison</title>",
            "<style>body{font-family:sans-serif;max-width:1500px;margin:25px auto}img{max-width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}</style>",
            f"<h1>{clip}: local bidirectional and separate-background comparison</h1>",
            "<p>D1/D2/D3: up to 20 uniform samples within +/-5/10/15 seconds. E: up to 10 samples from each past/future 10-second interval. "
            "The current frame is excluded; samples lie on the original five-frame grid. Cleanup: 3/9/.01/5; threshold: .12. "
            "E1 uses OR and E2 uses AND between background differences; both OR in the frame difference before cleanup.</p>",
            "<p>At clip boundaries, E1/E2 both use the available side if the other side has no samples. "
            "Black E background panels indicate an unavailable side. A/B all-True warmup masks are not detections. "
            "All new methods are offline and use future frames.</p>",
            "<p>Where the current frame overlaps the historical C samples, its background was recomputed "
            "using leave-one-out sampling. Original outputs are preserved as C_historical files.</p>",
            "<p><a href='observations.md'>Observations and candidate selection</a> · <a href='metrics.csv'>Measurements</a> · "
            "<a href='sample_plan.json'>Actual sample counts and time spans</a> · <a href='summary.json'>Timing and memory summary</a></p>",
            f"<p>Contact-sheet columns: {headings}. Rows follow the representative-frame order below.</p>",
            "<img src='contact_all.png'>"]
    for index in targets:
        html.append(f"<h2>f{index} / {index / info.fps:.3f}s</h2><table><tr><th>Method</th><th>State</th><th>Mask area</th></tr>")
        for row in [r for r in rows if r["frame"] == index]:
            html.append(f"<tr><td>{row['method']}</td><td>{row['phase']} / {row['boundary_policy']}</td><td>{row['final_area_ratio']:.2%}</td></tr>")
        html.extend([f"</table><p>Overlay panels, 3x3 order: {headings}</p><img src='f{index:04d}/comparison.png'>",
                     "<p>Backgrounds: input/A/B/C/D1/D2/D3/E past/E future</p>",
                     f"<img src='f{index:04d}/backgrounds.png'>"])
    (output / "report.html").write_text("\n".join(html), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["clip", "unique_sample_frames", "worker_wall_seconds", "peak_process_rss_bytes"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=list(CLIPS))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        for clip in CLIPS:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", clip], check=True)


if __name__ == "__main__":
    main()
