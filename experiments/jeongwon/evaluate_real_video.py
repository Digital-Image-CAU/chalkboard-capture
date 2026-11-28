"""Classical masks against the DeepLabV3 baseline on a real lecture video, in one pass.

    PYTHONPATH=. python experiments/jeongwon/evaluate_real_video.py VIDEO \
        [--reference clean_board.png] [--region x0,y0,x1,y1] [--step 5] [--start N] [--stop N] \
        [--output outputs/stage3/real_video/NAME]

Real videos have no true masks, so the mask scores are the *agreement* of P1 and P3 with
the baseline (pooled over all scored frames), together with the time per frame.

Every method also feeds a BoardAccumulator. With --reference (a frame of the same camera
with nobody in front of the board) the board rebuilt at the end of the clip is compared
with it: PSNR and SSIM on --region (default: the whole image), and the recovered area.
The reference must show the same writing as the end of the clip, otherwise the new
writing counts as an error for every method alike.

A reference taken when the instructor has just left says little at that very frame: the
raw video is then as clean as any rebuilt board. With --reference-at N (the frame of the
video the reference was taken at) the video is processed up to N, and the board of every
method is compared with the reference after each frame of the last --window seconds
before N, while the instructor is still in front: `psnr` and `ssim` are the means over
that window, `final_psnr` and `final_ssim` the values at frame N. Writing added during
the window counts as an error for every method alike.

Writes results.json, the final board of every method and one comparison image.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.eval import metrics
from chalkboard_capture.eval.evaluate import _region, json_safe
from chalkboard_capture.video.accumulate import BoardAccumulator
from chalkboard_capture.video.pipeline import fill_unknown, offline_mask, processing_size

CLASSICAL = ("P1", "P3")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--reference", help="image of the same camera with nobody in front")
    parser.add_argument("--region", help="board area x0,y0,x1,y1 in pixels (default: whole image)")
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--reference-at", type=int, default=None, help="frame index the reference was taken at")
    parser.add_argument("--window", type=float, default=10.0, help="seconds before --reference-at that are scored")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    from chalkboard_capture.baseline.segment import PersonSegmenter

    info = io.video_info(args.video)
    if args.reference_at is not None:
        args.stop = args.reference_at + 1
    reference = region = None
    if args.reference:
        reference = io.read_image(args.reference)
        region = _region(args.region, reference.shape[:2])
    window_start = None if args.reference_at is None else args.reference_at - round(args.window * info.fps)
    timeline = {}
    size = processing_size(info.width, info.height)
    # P1 reads up to 10 s around each frame (20 s of grid frames would do). P3 also reads
    # frames far ahead, outside such a window, so every grid frame is kept: about 0.7 MB
    # per frame at 640 x 360, fine for clips of a few minutes.
    keep = info.frame_count // args.step + 4
    methods = {}
    for preset in CLASSICAL:
        reader = io.GridReader(args.video, step=args.step, size=size, start=args.start, keep=keep)
        methods[preset] = offline_mask(reader, fps=info.fps, frame_count=info.frame_count, step=args.step,
                                       size=size, start=args.start, stop=args.stop, preset=preset)
    methods["baseline"] = PersonSegmenter()
    methods["no mask"] = lambda frame: np.zeros(frame.shape[:2], bool)

    counts = {name: {"tp": 0, "fp": 0, "fn": 0} for name in CLASSICAL}
    stats = {name: {"seconds": [], "area": [], "scored": 0, "warmup": 0} for name in methods}
    accs = {name: BoardAccumulator() for name in methods}
    shot = (-1.0, None, None)  # (baseline area, frame, masks) where the instructor hides most
    frames = 0
    for index, frame in io.iter_frames(args.video, step=args.step, start=args.start, stop=args.stop):
        frames += 1
        masks = {}
        for name, fn in methods.items():
            start = time.perf_counter()
            masks[name] = fn(frame)
            stats[name]["seconds"].append(time.perf_counter() - start)
            if masks[name].all():
                stats[name]["warmup"] += 1
            else:
                stats[name]["area"].append(float(masks[name].mean()))
            accs[name].update(frame, masks[name])
            if reference is not None and window_start is not None and index >= window_start:
                board = fill_unknown(accs[name].board, accs[name].known)
                timeline.setdefault(name, []).append(
                    (index, metrics.psnr(board, reference, region), metrics.ssim(board, reference, region)))
        truth = masks["baseline"]
        for name in CLASSICAL:
            if masks[name].all():
                continue
            stats[name]["scored"] += 1
            counts[name]["tp"] += int(np.count_nonzero(masks[name] & truth))
            counts[name]["fp"] += int(np.count_nonzero(masks[name] & ~truth))
            counts[name]["fn"] += int(np.count_nonzero(~masks[name] & truth))
        if float(truth.mean()) > shot[0]:
            shot = (float(truth.mean()), frame, masks)
        if frames % 50 == 0:
            print(f"{frames} frames", flush=True)

    rows = {}
    for name in methods:
        s = stats[name]
        row = {"frames": frames, "warmup": s["warmup"],
               "area": float(np.mean(s["area"])) if s["area"] else None,
               "ms_per_frame": 1000 * float(np.mean(s["seconds"]))}
        if name in counts:
            c = counts[name]
            total = c["tp"] + c["fp"] + c["fn"]
            row.update(scored=s["scored"],
                       iou=c["tp"] / total if s["scored"] and total else None,
                       precision=c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None,
                       recall=c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None)
        acc = accs[name]
        row["recovered"] = metrics.recovered_area(acc.known, region)
        if reference is not None:
            board = fill_unknown(acc.board, acc.known)
            row["final_psnr"] = metrics.psnr(board, reference, region)
            row["final_ssim"] = metrics.ssim(board, reference, region)
            if name in timeline:
                row["psnr"] = float(np.mean([p for _, p, _ in timeline[name]]))
                row["ssim"] = float(np.mean([q for _, _, q in timeline[name]]))
                row["window_frames"] = len(timeline[name])
            else:
                row["psnr"], row["ssim"] = row["final_psnr"], row["final_ssim"]
        rows[name] = row
        shown = "  ".join(f"{k} {v:.3f}" for k, v in row.items() if isinstance(v, float))
        print(f"{name:9s} {shown}", flush=True)

    out = args.output or Path("outputs/stage3/real_video") / Path(args.video).stem
    out.mkdir(parents=True, exist_ok=True)
    for name, acc in accs.items():
        io.write_image(out / f"board_{name.replace(' ', '_')}.png", fill_unknown(acc.board, acc.known))
    _, frame, masks = shot
    tiles = [frame]
    for name in (*CLASSICAL, "baseline"):
        tint = frame.copy()
        tint[masks[name]] = 0.45 * tint[masks[name]] + 0.55 * np.array([1.0, 0.15, 0.15], np.float32)
        tiles.append(tint)
    io.write_image(out / "masks.png", np.concatenate(tiles, axis=1))
    meta = {"video": Path(args.video).name, "width": info.width, "height": info.height, "fps": info.fps,
            "step": args.step, "start": args.start, "stop": args.stop, "processing_size": list(size),
            "reference": Path(args.reference).name if args.reference else None, "region": args.region,
            "reference_at": args.reference_at, "window_seconds": args.window if args.reference_at is not None else None,
            "timeline": {name: [list(t) for t in rows_] for name, rows_ in timeline.items()}}
    (out / "results.json").write_text(json.dumps(json_safe({**meta, "methods": rows}), indent=2, allow_nan=False))
    print(f"written {out}")


if __name__ == "__main__":
    main()
