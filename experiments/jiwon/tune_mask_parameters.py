"""Staged, one-factor-at-a-time D2 tuning. No segmentation ground truth exists.

Run prepare, threshold, inspect; then morphology --threshold T, inspect; finally
final --threshold T --candidates FILE. Each stage reuses exact saved masks/raws.
D2 float backgrounds are reconstructed once from the previous exact sample plan
and cached as .npy, avoiding quantization of median values through a PNG.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.video.mask import median_background, difference_mask, clean_mask
from compare_background import overlay, write_json


ROOT = Path("outputs/stage3/mask/parameter_tuning")
FRAMES = {
    "clipA": [140, 215, 260, 425, 600, 1500],
    "clipB": [140, 450, 600, 750, 1350, 1500, 2100, 2395],
}
ABSENT = {"clipA": [260, 600], "clipB": [450, 600, 750, 1500]}
MANUAL = {"clipA": [140, 215, 260, 1500], "clipB": [140, 750, 1500, 2100]}
BASE = dict(threshold=0.12, open_size=3, close_size=9, min_area_ratio=0.01, dilate_size=5)


def key(config):
    return (f"t{config['threshold']:.2f}_o{config['open_size']}_c{config['close_size']}"
            f"_a{config['min_area_ratio']:.4f}_d{config['dilate_size']}").replace(".", "p")


def rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def prepare():
    for clip, targets in FRAMES.items():
        root = ROOT / clip
        old = Path("outputs/stage3/mask") / f"{clip}_bidirectional"
        summary = json.loads((old / "summary.json").read_text())
        plans = json.loads((old / "sample_plan.json").read_text())
        old_rows = list(csv.DictReader((old / "metrics.csv").open()))
        manual = []
        for index in targets:
            folder = root / "inputs" / f"f{index:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            plan = plans[str(index)]["D2"]
            assert index not in plan["indices"] and len(plan["indices"]) <= 20
            frames = [io.read_image(old / "sample_cache" / f"f{i:04d}.png") for i in plan["indices"]]
            bg = median_background(np.stack(frames, axis=0))
            del frames
            frame = io.read_image(old / f"f{index:04d}" / "input.png")
            prev = io.read_image(old / "sample_cache" / f"f{index-5:04d}.png")
            np.save(folder / "background.npy", bg)
            io.write_image(folder / "background.png", bg)
            io.write_image(folder / "input.png", frame)
            io.write_image(folder / "previous.png", prev)
            write_json(folder / "sample_plan.json", plan)
            raw = difference_mask(frame, bg, 0.12) | difference_mask(frame, prev, 0.12)
            previous_raw = io.read_image(old / f"f{index:04d}" / "D2_raw.png")[..., 0] > 0.5
            np.testing.assert_array_equal(raw, previous_raw)
            np.save(folder / "raw_0p12.npy", raw)
            original_mask = io.read_image(old / f"f{index:04d}" / "D2_mask.png")[..., 0] > 0.5
            config_folder = root / "configurations" / key(BASE) / f"f{index:04d}"
            config_folder.mkdir(parents=True, exist_ok=True)
            np.save(config_folder / "mask.npy", original_mask)
            io.write_image(config_folder / "mask.png", original_mask)
            io.write_image(config_folder / "overlay.png", overlay(frame, original_mask))
            previous_row = next(r for r in old_rows if int(r["frame"]) == index and r["method"] == "D2")
            write_json(config_folder / "measurement.json", dict(clean_seconds=float(previous_row["combine_clean_seconds"]),
                       source="historical_D2", final_area_ratio=float(original_mask.mean()), raw_area_ratio=float(raw.mean())))
            if index in MANUAL[clip]:
                annotation_folder = root / "manual_ground_truth_inputs"
                io.write_image(annotation_folder / f"f{index:04d}_640.png", frame)
                source_frames = io.iter_frames(summary["source"], start=index, stop=index+1)
                try:
                    actual, original = next(source_frames)
                    assert actual == index
                    io.write_image(annotation_folder / f"f{index:04d}_source1080.png", original)
                finally:
                    source_frames.close()
                manual.append(dict(source_frame=index, time_s=index / summary["video"]["fps"],
                                   source=summary["source"], input_shape=list(frame.shape),
                                   image_640=f"f{index:04d}_640.png", image_source=f"f{index:04d}_source1080.png",
                                   annotation_status="NOT ANNOTATED; no automatic mask is ground truth"))
        write_json(root / "manual_ground_truth_inputs" / "manifest.json", dict(
            frames=manual, intended_annotation="Manual bool HxW, True=instructor, at 640x360. Do not treat generated masks as truth."))
        write_json(root / "selection.json", dict(representatives=targets, visually_absent=ABSENT[clip],
                   manual_annotation_frames=MANUAL[clip], baseline=BASE,
                   D2="same previous ±10s sample plan, target excluded, <=20 samples",
                   reference_images_used=False, exact_previous_raw_at_012_verified=True))
        print(f"Prepared {clip}: {len(targets)} exact D2 inputs, {len(manual)} unannotated source frames", flush=True)


def run_config(clip, index, config):
    root = ROOT / clip
    folder = root / "configurations" / key(config) / f"f{index:04d}"
    if (folder / "mask.npy").exists():
        return np.load(folder / "mask.npy"), json.loads((folder / "measurement.json").read_text()), True
    inputs = root / "inputs" / f"f{index:04d}"
    frame = io.read_image(inputs / "input.png")
    threshold_tag = f"{config['threshold']:.2f}".replace(".", "p")
    raw_file = inputs / f"raw_{threshold_tag}.npy"
    difference_seconds = 0.0
    if raw_file.exists():
        raw = np.load(raw_file)
    else:
        background = np.load(inputs / "background.npy")
        previous = io.read_image(inputs / "previous.png")
        start = perf_counter()
        raw = difference_mask(frame, background, config["threshold"]) | difference_mask(frame, previous, config["threshold"])
        difference_seconds = perf_counter() - start
        np.save(raw_file, raw)
    start = perf_counter()
    final = clean_mask(raw, **{k: v for k, v in config.items() if k != "threshold"})
    elapsed = perf_counter() - start
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "mask.npy", final)
    io.write_image(folder / "mask.png", final)
    io.write_image(folder / "overlay.png", overlay(frame, final))
    measured = dict(clean_seconds=elapsed, new_raw_difference_seconds=difference_seconds,
                    source="new_measurement", final_area_ratio=float(final.mean()), raw_area_ratio=float(raw.mean()))
    write_json(folder / "measurement.json", measured)
    return final, measured, False


def comparison_grid(panels):
    columns = 3
    padded = panels + [np.zeros_like(panels[0])] * ((-len(panels)) % columns)
    return np.concatenate([np.concatenate(padded[i:i+columns], axis=1)
                           for i in range(0, len(padded), columns)], axis=0)


def group(clip, name, configurations):
    root = ROOT / clip
    rows = []
    thumbnails = []
    for index in FRAMES[clip]:
        frame = io.read_image(root / "inputs" / f"f{index:04d}" / "input.png")
        panels = [frame]
        for label, config in configurations:
            final, measured, reused = run_config(clip, index, config)
            panels.append(overlay(frame, final))
            rows.append(dict(clip=clip, frame=index, group=name, variant=label, configuration=key(config),
                             presence="visually_absent" if index in ABSENT[clip] else "instructor_present",
                             **config, final_area_ratio=measured["final_area_ratio"], raw_area_ratio=measured["raw_area_ratio"],
                             clean_seconds=measured["clean_seconds"], reused=reused, timing_source=measured["source"]))
        io.write_image(root / name / f"f{index:04d}_comparison.png", comparison_grid(panels))
        thumbnails.append(np.concatenate([p[::2, ::2] for p in panels], axis=1))
        print(f"{clip} {name} f{index}: " + ", ".join(
            f"{r['variant']}={r['final_area_ratio']:.3%}" for r in rows if r['frame']==index), flush=True)
    io.write_image(root / name / "contact.png", np.concatenate(thumbnails, axis=0))
    write_json(root / name / "variants.json", [dict(label=label, **config) for label, config in configurations])
    with (root / name / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    for clip in FRAMES:
        root = ROOT / clip
        rows = []
        groups = []
        for name in ["threshold", "closing", "opening", "min_area", "dilation", "final_candidates"]:
            if (root / name / "metrics.csv").exists():
                rows.extend(list(csv.DictReader((root / name / "metrics.csv").open())))
                groups.append(name)
        if not rows:
            continue
        with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        selected = "final_candidates" if "final_candidates" in groups else groups[0]
        shutil_source = root / selected / "contact.png"
        (root / "contact_all.png").write_bytes(shutil_source.read_bytes())
        html = [f"<!doctype html><meta charset='utf-8'><title>{clip} D2 tuning</title>",
                "<style>body{font-family:sans-serif;max-width:1600px;margin:25px auto}img{max-width:100%}td,th{padding:6px;border:1px solid #ccc}table{border-collapse:collapse}</style>",
                f"<h1>{clip}: D2 parameter comparisons</h1>",
                "<p>The previous D2 background (up to 20 samples within +/-10 seconds) is reconstructed and cached as exact floating-point values. "
                "No instructor ground truth is available, so IoU and accuracy are not calculated. Area describes the amount masked. "
                "Frames with no visible instructor are identified separately.</p>",
                "<p><a href='observations.md'>Observations, recommendations, and limitations</a> · <a href='metrics.csv'>All measurements</a> · "
                "<a href='manual_ground_truth_inputs/manifest.json'>Unannotated source frames for manual masks</a></p>"]
        for name in groups:
            variants = json.loads((root / name / "variants.json").read_text())
            html.append(f"<h2>{name}</h2><p>Columns: input / " + " / ".join(v["label"] for v in variants) + "</p>")
            html.append("<p>" + "<br>".join(str(v) for v in variants) + "</p>")
            html.append(f"<img src='{name}/contact.png'><table><tr><th>Variant</th><th>Mean area, instructor absent</th><th>Maximum area, instructor absent</th></tr>")
            for variant in variants:
                values = [float(r["final_area_ratio"]) for r in rows if r["group"] == name and r["variant"] == variant["label"] and r["presence"] == "visually_absent"]
                html.append(f"<tr><td>{variant['label']}</td><td>{np.mean(values):.3%}</td><td>{max(values):.3%}</td></tr>")
            html.append("</table>")
            for index in FRAMES[clip]:
                html.append(f"<details><summary>f{index}: individual comparison</summary><img src='{name}/f{index:04d}_comparison.png'></details>")
        (root / "report.html").write_text("\n".join(html), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["prepare", "threshold", "morphology", "final", "report"])
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "threshold":
        for clip in FRAMES:
            group(clip, "threshold", [(f"T={t:.2f}", {**BASE, "threshold": t}) for t in [0.08, 0.10, 0.12, 0.15, 0.18]])
    elif args.phase == "morphology":
        reference = {**BASE, "threshold": args.threshold}
        for clip in FRAMES:
            for name, parameter, values in [
                ("closing", "close_size", [5, 9, 15, 21]),
                ("opening", "open_size", [1, 3, 5]),
                ("min_area", "min_area_ratio", [0.0025, 0.005, 0.01, 0.02]),
                ("dilation", "dilate_size", [3, 5, 9])]:
                group(clip, name, [(f"{parameter}={v}", {**reference, parameter: v}) for v in values])
    elif args.phase == "final":
        if not args.candidates:
            parser.error("final phase requires --candidates JSON")
        candidates = json.loads(args.candidates.read_text())
        if not 2 <= len(candidates) <= 3:
            parser.error("provide only 2 or 3 final candidate combinations")
        configurations = [("original_D2", BASE), ("threshold_only", {**BASE, "threshold": args.threshold})]
        configurations.extend((c["label"], {**BASE, **c["parameters"]}) for c in candidates)
        for clip in FRAMES:
            group(clip, "final_candidates", configurations)
    report()
    measurement = dict(phase=args.phase, wall_seconds=perf_counter()-start, peak_process_rss_bytes=rss(),
                       threshold=args.threshold, scope="This phase process includes both clips, I/O and report generation. Cached trials reuse earlier measurements.")
    write_json(ROOT / f"performance_{args.phase}.json", measurement)
    print(json.dumps(measurement), flush=True)


if __name__ == "__main__":
    main()
