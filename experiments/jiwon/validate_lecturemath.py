"""Visual LectureMath generalization check; fixed settings, no parameter search.

Actual InstructorMasker is replayed only over the history needed by each target.
P1/P2/P3 share exact D2 samples and medians. No ground-truth segmentation scores.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from dataclasses import asdict
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.core import morphology, components
from compare_background import write_json, overlay, stats
from compare_bidirectional_background import plan_for
from chalkboard_capture.video.mask import InstructorMasker, median_background, difference_mask, clean_mask


ROOT = Path("outputs/stage3/mask/lecturemath_validation")
DATA = Path("data/stage3/lecturemath")
VIDEOS = {
    "short": ("chalk_short_spring_2B-uTNvJCb0.mp4", "chalk_short_spring"),
    "long": ("chalk_long_matrix_inverse_0nRtui_rJnU.mp4", "chalk_long_matrix_inverse"),
}
SCOUT_SECONDS = {"short": [0, 10, 25, 40, 55, 70, 90, 110, 130, 140],
                 "long": [0, 13.7, 60, 170, 280, 430, 640, 720]}
TARGETS = {"short": [0, 250, 625, 1000, 1375, 1750, 2250, 2750, 3250, 3500],
           "long": [0, 410, 5095, 8390, 12885, 19180, 21580]}
PARAMETERS = {
    "P1": dict(threshold=0.12, open_size=3, close_size=9, min_area_ratio=0.01, dilate_size=5),
    "P2": dict(threshold=0.12, open_size=1, close_size=15, min_area_ratio=0.02, dilate_size=5),
    "P3": dict(threshold=0.10, open_size=1, close_size=15, min_area_ratio=0.02, dilate_size=5),
}


def small(frame):
    factor = frame.shape[1] // 640
    if factor < 1 or frame.shape[:2] != (360 * factor, 640 * factor):
        raise ValueError("Expected an exact integer scale to 640x360")
    return frame[::factor, ::factor].copy()


def read_at(path, index):
    frames = io.iter_frames(path, start=index, stop=index + 1)
    try:
        actual, frame = next(frames)
        assert actual == index
        return small(frame)
    finally:
        frames.close()


def scout(clip):
    filename, gt_name = VIDEOS[clip]
    path = DATA / filename
    info = io.video_info(path)
    output = ROOT / clip / "scout"
    thumbnails, entries = [], []
    for seconds in SCOUT_SECONDS[clip]:
        index = min((info.frame_count - 1) // 5 * 5, int(round(seconds * info.fps / 5)) * 5)
        frame = read_at(path, index)
        io.write_image(output / f"f{index:05d}.png", frame)
        thumbnails.append(frame[::2, ::2])
        entries.append(dict(frame=index, time_s=index / info.fps))
    while len(thumbnails) % 4:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    contact = np.concatenate([np.concatenate(thumbnails[i:i+4], axis=1)
                              for i in range(0, len(thumbnails), 4)], axis=0)
    io.write_image(output / "contact.png", contact)
    checks = []
    xml = DATA / "groundtruth" / gt_name / "segments.xml"
    for entry in ET.parse(xml).getroot().findall(".//VideoKeyFrame"):
        xml_index = int(entry.findtext("Index"))
        seconds = float(entry.findtext("AbsTime")) / 1000
        local_index = min(info.frame_count-1, round(seconds * info.fps))
        reference = io.read_image(xml.parent / "keyframes" / f"{xml_index}.png")
        current = read_at(path, local_index)
        io.write_image(output / f"xml{xml_index}_local{local_index}.png",
                       np.concatenate([small(reference), current], axis=1))
        checks.append(dict(xml_index=xml_index, xml_abs_time_ms=float(entry.findtext("AbsTime")),
                           assumed_time_s=seconds, local_candidate_frame=local_index,
                           local_time_s=local_index / info.fps, xml_index_in_local_range=xml_index < info.frame_count,
                           implied_annotation_fps=xml_index / seconds,
                           status="Candidate from treating AbsTime as ms; visual board-state check required; not segmentation ground truth"))
    write_json(output / "manifest.json", dict(source=str(path.resolve()), video=asdict(info),
               duration_s=info.frame_count / info.fps, representatives=entries, xml_checks=checks,
               speaker_polygon="Meaning/coordinates not verified; not used as ground truth",
               binary="Board stroke masks, not instructor masks; not used as ground truth"))
    print(clip, json.dumps(entries), flush=True)


class Cache:
    def __init__(self, path):
        self.path = path
        self.frames = OrderedDict()

    def get(self, index):
        if index not in self.frames:
            self.frames[index] = io.read_image(self.path / f"f{index:05d}.png")
            if len(self.frames) > 24:
                self.frames.popitem(last=False)
        self.frames.move_to_end(index)
        return self.frames[index]


def baseline_history(index):
    if index == 0:
        return [0]
    last_sample = ((index - 1) // 15) * 15
    start = max(0, last_sample - 9 * 15)
    return list(range(start, index + 1, 5))


def area_diagnostic(raw, folder, index):
    """Inspect existing P2 pre-area components, not another tuned setting."""
    closed = morphology.closing(morphology.opening(raw, 1), 15)
    labels, n = components.label(closed, 8)
    areas = components.areas(labels, n)
    entries = []
    for value in range(1, n + 1):
        if areas[value] < 500:
            continue
        y, x = np.where(labels == value)
        entries.append(dict(pixels=int(areas[value]), ratio=float(areas[value]/closed.size),
                            bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)],
                            retained_at_002=bool(areas[value] >= 4608)))
    write_json(folder / "P2_component_areas.json", dict(
        frame=index, stage="P2 after opening=1 and closing=15, before min_area",
        threshold_pixels_001=2304, threshold_pixels_002=4608,
        components_at_least_500_pixels=entries, scope="Descriptive component boxes, not semantic ground truth"))


def ranges(indices, max_gap):
    result = []
    start = end = indices[0]
    for index in indices[1:]:
        if index - end > max_gap:
            result.append((start, end + 1))
            start = index
        end = index
    result.append((start, end + 1))
    return result


def validate(clip):
    source = DATA / VIDEOS[clip][0]
    output = ROOT / clip
    info = io.video_info(source)
    targets = TARGETS[clip]
    grid = np.arange(0, info.frame_count, 5)
    plans = {i: plan_for(i, grid, info.fps)["D2"] for i in targets}
    histories = {i: baseline_history(i) for i in targets}
    needed = set(targets) | {i-5 for i in targets if i >= 5}
    for index in targets:
        needed.update(plans[index])
        needed.update(histories[index])
    started = perf_counter()
    decode_start = perf_counter()
    blocks = ranges(sorted(needed), max_gap=int(info.fps * 2))
    input_decode_count = 0
    for start, stop in blocks:
        for index, original in io.iter_frames(source, step=5, start=start, stop=stop):
            input_decode_count += 1
            if index in needed:
                io.write_image(output / "sample_cache" / f"f{index:05d}.png", small(original))
                if index in targets:
                    io.write_image(output / f"f{index:05d}" / "source_native.png", original)
    decode_seconds = perf_counter() - decode_start
    cache = Cache(output / "sample_cache")
    rows, contact, sampling = [], [], {}
    for index in targets:
        folder = output / f"f{index:05d}"
        frame = cache.get(index)
        io.write_image(folder / "input.png", frame)
        # Correct sampling phase: history begins at a source index divisible by
        # 15. The last ten prior samples and f-5 completely determine state.
        # Earlier masks do not feed back into InstructorMasker's background.
        masker = InstructorMasker(window=10, sample_every=3, threshold=0.12)
        history_start = perf_counter()
        result = baseline_bg = None
        selected_seconds = None
        for history_index in histories[index]:
            current = cache.get(history_index)
            if history_index == index:
                baseline_bg = masker._background
                previous = masker._prev
                start = perf_counter()
                result = masker(current)
                selected_seconds = perf_counter() - start
            else:
                masker(current)
        history_seconds = perf_counter() - history_start
        if baseline_bg is not None:
            raw = difference_mask(frame, baseline_bg, 0.12) | difference_mask(frame, previous, 0.12)
        else:
            raw = np.zeros(frame.shape[:2], bool)
        for name, image in [("background", baseline_bg if baseline_bg is not None else np.zeros_like(frame)),
                            ("raw", raw), ("mask", result), ("overlay", overlay(frame, result))]:
            io.write_image(folder / f"Baseline_{name}.png", image)
        baseline_overlay = overlay(frame, result)
        last_sample = ((index - 1) // 15) * 15 if index else -1
        baseline_samples = list(range(max(0, last_sample - 135), last_sample + 1, 15)) if index else []
        rows.append(dict(clip=clip, frame=index, time_s=index/info.fps, method="Baseline",
                         phase="normal" if baseline_bg is not None else "warmup_all_true",
                         threshold=.12, open_size=5, close_size=25, min_area_ratio=.01, dilate_size=15,
                         final_area_ratio=float(result.mean()), raw_area_ratio=float(raw.mean()) if baseline_bg is not None else None,
                         background_seconds=None, mask_seconds=selected_seconds, replay_seconds=history_seconds,
                         sample_indices=json.dumps(baseline_samples),
                         sampling_span_s=(baseline_samples[-1]-baseline_samples[0])/info.fps if baseline_samples else None))
        indices = plans[index]
        assert index not in indices
        read_start = perf_counter()
        samples = [cache.get(i) for i in indices]
        median_start = perf_counter()
        background = median_background(np.stack(samples, axis=0))
        median_seconds = perf_counter() - median_start
        build_seconds = perf_counter() - read_start
        del samples
        np.save(folder / "D2_background.npy", background)
        io.write_image(folder / "D2_background.png", background)
        previous = cache.get(index-5) if index else None
        raw_cache = {}
        overlays = [baseline_overlay]
        sampling[str(index)] = dict(D2_samples=indices, D2_count=len(indices),
                                   D2_start_s=indices[0]/info.fps, D2_end_s=indices[-1]/info.fps,
                                   D2_span_s=(indices[-1]-indices[0])/info.fps,
                                   D2_median_seconds=median_seconds, D2_build_seconds=build_seconds,
                                   baseline_replay_indices=histories[index], baseline_sample_indices=baseline_samples)
        for method, parameters in PARAMETERS.items():
            threshold = parameters["threshold"]
            if threshold not in raw_cache:
                start = perf_counter()
                raw = difference_mask(frame, background, threshold)
                if previous is not None:
                    raw |= difference_mask(frame, previous, threshold)
                raw_cache[threshold] = (raw, perf_counter()-start)
            raw, difference_seconds = raw_cache[threshold]
            start = perf_counter()
            final = clean_mask(raw, **{k:v for k,v in parameters.items() if k != "threshold"})
            clean_seconds = perf_counter() - start
            over = overlay(frame, final)
            for name, image in [("raw", raw), ("mask", final), ("overlay", over)]:
                io.write_image(folder / f"{method}_{name}.png", image)
            if method == "P2" and (clip, index) in [("short", 3250), ("long", 19180)]:
                area_diagnostic(raw, folder, index)
            rows.append(dict(clip=clip, frame=index, time_s=index/info.fps, method=method, phase="normal_offline",
                             **parameters, final_area_ratio=float(final.mean()), raw_area_ratio=float(raw.mean()),
                             background_seconds=median_seconds, mask_seconds=difference_seconds+clean_seconds,
                             replay_seconds=None, sample_indices=json.dumps(indices),
                             sampling_span_s=(indices[-1]-indices[0])/info.fps))
            overlays.append(over)
        panels = [frame] + overlays
        io.write_image(folder / "comparison.png", np.concatenate(panels, axis=1))
        io.write_image(folder / "background_comparison.png", np.concatenate([
            frame, baseline_bg if baseline_bg is not None else np.zeros_like(frame), background], axis=1))
        contact.append(np.concatenate([p[::2, ::2] for p in panels], axis=1))
        print(clip,index,{r['method']:round(r['final_area_ratio'],4) for r in rows if r['frame']==index},flush=True)
    io.write_image(output / "contact_all.png", np.concatenate(contact,axis=0))
    with (output / "metrics.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(output / "sampling.json",sampling)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary=dict(clip=clip,source=str(source.resolve()),video=asdict(info),duration_s=info.frame_count/info.fps,
                 targets=targets,parameters=PARAMETERS,
                 baseline=dict(window=10,sample_every=3,threshold=.12,cleanup=[5,25,.01,15],
                               caveat="Actual class defaults; cleanup differs from P1/P2/P3 and prior cleaned A comparison",
                               replay="Last ten prior samples on global 15-source-frame phase plus previous input; no full-video replay"),
                 unique_cached_frames=len(needed),decode_blocks=blocks,decoded_input_count=input_decode_count,
                 sample_decode_seconds=decode_seconds,worker_wall_seconds=perf_counter()-started,
                 peak_process_rss_bytes=int(peak if sys.platform=='darwin' else peak*1024),
                 memory_scope="One clip, all methods, decoder, bounded 24-frame LRU and image writes",
                 method_stats={m:dict(mask_seconds=stats([r['mask_seconds'] for r in rows if r['method']==m and r['phase']!='warmup_all_true']),
                                      area_ratio=stats([r['final_area_ratio'] for r in rows if r['method']==m and r['phase']!='warmup_all_true']))
                               for m in ['Baseline','P1','P2','P3']},
                 D2_median_seconds=stats([r['D2_median_seconds'] for r in sampling.values()]),
                 caveats=['No ground-truth person masks; no IoU/precision/recall.',
                          'P1/P2 share raw .12; P1/P2/P3 share D2 background cost; do not multiply shared cost.',
                          'Long f0 is an edited small-picture intro, treated as separate scene-transition stress case.',
                          'No absent instructor frame established in selected scout; no absence accuracy claims.'])
    write_json(output / "summary.json",summary)
    html=[f"<!doctype html><meta charset='utf-8'><title>LectureMath {clip}</title>",
          "<style>body{font-family:sans-serif;max-width:1600px;margin:25px auto}img{max-width:100%}</style>",
          f"<h1>LectureMath {clip}: visual generalization check</h1>",
          "<p>Columns: input / Baseline / P1 / P2 / P3. Baseline: actual InstructorMasker(10,3,.12), default cleanup 5/25/.01/15. "
          "P1: D2 .12·3/9/.01/5, P2: D2 .12·1/15/.02/5, P3: D2 .10·1/15/.02/5. "
          "Background and cleanup settings both differ, so Baseline/P differences cannot be attributed to background estimation alone.</p>",
          "<p>The first Baseline input has an all-True warmup mask. D2 excludes the current frame and uses future frames offline. "
          "Long f0 is an edited introduction. XML/binary/speaker polygons were not used as instructor ground truth.</p>",
          "<p><a href='observations.md'>Observations, recommendations, and limitations</a> · <a href='metrics.csv'>Measurements</a> · "
          "<a href='sampling.json'>Actual samples and history</a> · <a href='summary.json'>Timing and memory</a> · "
          "<a href='scout/manifest.json'>XML time-alignment candidates</a></p><img src='contact_all.png'>"]
    for index in targets:
        html.extend([f"<h2>f{index} / {index/info.fps:.3f}s</h2><p>Input/Baseline/P1/P2/P3</p>",
                     f"<img src='f{index:05d}/comparison.png'><p>Backgrounds: input/Baseline/D2 (shared by P1-P3)</p>",
                     f"<img src='f{index:05d}/background_comparison.png'>"])
    (output / "report.html").write_text('\n'.join(html),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['clip','unique_cached_frames','decoded_input_count','worker_wall_seconds','peak_process_rss_bytes']}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["scout", "validate"], required=True)
    parser.add_argument("--clip", choices=["short", "long"], required=True)
    args = parser.parse_args()
    if args.phase == "scout":
        scout(args.clip)
    else:
        validate(args.clip)


if __name__ == "__main__":
    main()
