"""Evaluation script: the numbers of the report.

Owner: data / evaluation

    python -m chalkboard_capture.eval.evaluate slides VIDEO TRUTH.txt
    python -m chalkboard_capture.eval.evaluate masks  VIDEO [--truth MASK_DIR]
    python -m chalkboard_capture.eval.evaluate video  VIDEO REFERENCE.png

slides  Stage 1: precision / recall of the detected slide changes against a
        ground-truth file (one slide-change frame index per line).
masks   Stage 3: our classical instructor masks against the neural baseline, or
        each of them against ground-truth masks when a folder is given.
video   Stage 3: board rebuilt with each mask, compared with an instructor-free
        reference image (PSNR, SSIM, recovered area).

The functions take frames and callables, never paths: the command-line part at
the bottom does the reading. A part of the pipeline that is not written yet
(`NotImplementedError`) is reported as such instead of stopping the script.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.eval import metrics

MaskFn = Callable[[np.ndarray], np.ndarray]
Frames = Iterable[tuple[int, np.ndarray]]

MASK_METHODS = ("rolling", "offline", "baseline")
NOT_IMPLEMENTED = "not implemented yet"


# --------------------------------------------------------------------------- Stage 1


def read_changes(path: str | Path) -> list[int]:
    """Ground-truth slide changes: one frame index per line, `#` starts a comment."""
    changes = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            changes.append(int(line))
    return sorted(changes)


def evaluate_slides(frames: Frames, truth: list[int], tolerance: int = 15, **params) -> dict:
    """Run Stage 1 on `frames` and score the detected slide changes against `truth`.

    A change is the first frame of every slide except the first one.
    `params` are passed to `extract_slides` (threshold, min_frames, ...).
    """
    from chalkboard_capture.slides.detect import extract_slides

    slides = extract_slides(frames, **params)
    detected = [s.start for s in slides[1:]]
    precision, recall = metrics.slide_change_pr(detected, truth, tolerance)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "slides": len(slides),
        "detected": detected,
        "truth": list(truth),
        "tolerance": tolerance,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# --------------------------------------------------------------------------- Stage 3: masks


def evaluate_masks(
    frames: Frames,
    mask_fns: dict[str, MaskFn],
    reference: str | Callable[[int], np.ndarray | None],
) -> dict[str, dict]:
    """Score every mask function on the same frames.

    reference  name of the mask function used as reference (e.g. "baseline"), or a
               function frame_index -> ground-truth mask (None when a frame has none).

    Per method: mean IoU / precision / recall / F1 over the scored frames, mean mask
    area, mean time per frame. A mask that is True everywhere is the "I do not know
    yet" answer of our maskers (warm-up): it is counted in `warmup` and not scored.
    The same holds for the reference method: while it warms up it is not a truth,
    and no method is scored on that frame.
    A method that is not written yet gets {"error": "not implemented yet"}.
    """
    by_name = isinstance(reference, str)
    if by_name and reference not in mask_fns:
        raise ValueError(f"reference {reference!r} is not one of {sorted(mask_fns)}")
    stats = {
        name: {"scores": [], "area": [], "seconds": [], "warmup": 0, "frames": 0}
        for name in mask_fns
    }
    errors: dict[str, str] = {}

    for index, frame in frames:
        masks = {}
        for name, fn in mask_fns.items():
            if name in errors:
                continue
            start = time.perf_counter()
            try:
                masks[name] = fn(frame)
            except NotImplementedError:
                errors[name] = NOT_IMPLEMENTED
                continue
            stats[name]["seconds"].append(time.perf_counter() - start)
            stats[name]["frames"] += 1
        truth = masks.get(reference) if by_name else reference(index)
        if by_name and truth is not None and truth.all():
            truth = None  # the reference is still warming up: nothing to compare with
        for name, mask in masks.items():
            if mask.all():
                stats[name]["warmup"] += 1
                continue
            stats[name]["area"].append(float(mask.mean()))
            if truth is not None and not (by_name and name == reference):
                stats[name]["scores"].append(metrics.mask_scores(mask, truth))

    results: dict[str, dict] = {}
    for name, s in stats.items():
        if name in errors:
            results[name] = {"error": errors[name]}
            continue
        row = {
            "frames": s["frames"],
            "warmup": s["warmup"],
            "scored": len(s["scores"]),
            "area": float(np.mean(s["area"])) if s["area"] else None,
            "ms_per_frame": 1000 * float(np.mean(s["seconds"])) if s["seconds"] else None,
        }
        for key in ("iou", "precision", "recall", "f1"):
            row[key] = float(np.mean([x[key] for x in s["scores"]])) if s["scores"] else None
        results[name] = row
    return results


# --------------------------------------------------------------------------- Stage 3: board


def evaluate_reconstruction(
    frames: Frames,
    mask_fns: dict[str, MaskFn],
    reference: np.ndarray,
    region: np.ndarray | None = None,
    accumulator: Callable[[], object] | None = None,
) -> dict[str, dict]:
    """Rebuild the board with every mask function and compare it with `reference`.

    reference    instructor-free image with the same framing, RGB float32 (H, W, 3).
    region       optional bool (H, W) mask of the board area; the rest is ignored.
    accumulator  factory of the accumulator (default: BoardAccumulator).

    PSNR and SSIM are measured on the recovered pixels of the region only, so they
    must be read together with `recovered` (fraction of the region that was seen
    without the instructor). The extra row "last frame" is the input video itself:
    its last frame against the reference, the score to beat.
    """
    if accumulator is None:
        from chalkboard_capture.video.accumulate import BoardAccumulator as accumulator

    if region is None:
        region = np.ones(reference.shape[:2], bool)
    accs = {name: accumulator() for name in mask_fns}
    errors: dict[str, str] = {}
    last = None
    count = 0
    for _, frame in frames:
        if frame.shape != reference.shape:
            raise ValueError(f"frame {frame.shape} and reference {reference.shape} differ")
        last, count = frame, count + 1
        for name, fn in mask_fns.items():
            if name in errors:
                continue
            try:
                accs[name].update(frame, fn(frame))
            except NotImplementedError:
                errors[name] = NOT_IMPLEMENTED
    if last is None:
        raise ValueError("no frame to evaluate")

    results: dict[str, dict] = {
        "last frame": {
            "frames": count,
            "recovered": 1.0,
            "psnr": metrics.psnr(last, reference, region),
            "ssim": metrics.ssim(last, reference, region),
        }
    }
    for name, acc in accs.items():
        if name in errors:
            results[name] = {"error": errors[name]}
            continue
        known = np.zeros_like(region) if acc.known is None else acc.known & region
        row = {"frames": count, "recovered": metrics.recovered_area(known, region)}
        if known.any():
            row["psnr"] = metrics.psnr(acc.board, reference, known)
            row["ssim"] = metrics.ssim(acc.board, reference, known)
        else:
            row["psnr"] = row["ssim"] = None
        results[name] = row
    return results


# --------------------------------------------------------------------------- mask functions


def frame_reader(video: str | Path) -> Callable[[int], tuple[int, np.ndarray]]:
    """Random access to one frame of `video`, as OfflineInstructorMasker expects."""

    def read(index: int) -> tuple[int, np.ndarray]:
        source = io.iter_frames(video, start=index, stop=index + 1)
        try:
            return next(source)
        except StopIteration as error:
            raise EOFError(f"missing frame {index} in {video}") from error
        finally:
            source.close()

    return read


def make_mask_fn(
    method: str, video: str | Path, step: int = 5, start: int = 0, stop: int | None = None,
    preset: str = "P1",
) -> MaskFn:
    """Build a mask function by name: "rolling", "offline" (classical) or "baseline" (DeepLabV3).

    `preset` chooses the OfflineInstructorMasker preset ("P1" or "P3").

    Raises NotImplementedError when the method is not available in this checkout.
    """
    if method == "baseline":
        from chalkboard_capture.baseline.segment import PersonSegmenter

        return PersonSegmenter()
    if method == "rolling":
        from chalkboard_capture.video.mask import InstructorMasker

        return InstructorMasker()
    if method == "offline":
        from chalkboard_capture.video import mask as mask_module

        if getattr(mask_module, "OfflineInstructorMasker", None) is None:
            raise NotImplementedError("OfflineInstructorMasker")
        from chalkboard_capture.video.pipeline import offline_mask, processing_size

        info = io.video_info(video)
        size = processing_size(info.width, info.height)
        if preset == "P3":
            # P3 also reads the last frame of the scene, far ahead: keep every grid frame
            # (about 0.7 MB each at 640 x 360).
            keep = info.frame_count // step + 4
        else:
            # P1 reads frames up to 10 s around each target: keep 20 s of grid frames.
            keep = int(np.ceil(2 * 10.0 * info.fps / step)) + 4
        reader = io.GridReader(video, step=step, size=size, start=start, keep=keep)
        return offline_mask(reader, fps=info.fps, frame_count=info.frame_count, step=step,
                            size=size, start=start, stop=stop, preset=preset)
    raise ValueError(f"unknown mask method {method!r}, expected one of {MASK_METHODS}")


def _mask_fns(args: argparse.Namespace) -> tuple[dict[str, MaskFn], dict[str, dict]]:
    fns, unavailable = {}, {}
    for method in args.methods:
        try:
            fns[method] = make_mask_fn(method, args.video, args.step, args.start, args.stop)
        except NotImplementedError:
            unavailable[method] = {"error": NOT_IMPLEMENTED}
        except ImportError as error:
            unavailable[method] = {"error": f"missing dependency ({error.name})"}
        except (OSError, RuntimeError, ValueError) as error:
            # e.g. the baseline weights cannot be downloaded, or --stop is past the end of
            # the video: this method is reported as unavailable, the others still run.
            unavailable[method] = {"error": f"unavailable ({type(error).__name__}: {error})"}
    return fns, unavailable


def truth_masks(folder: str | Path) -> Callable[[int], np.ndarray | None]:
    """Ground-truth masks from a folder: the file name ends with the frame index
    (mask_000120.png, f120.png ...), white = instructor."""
    paths = {}
    for path in Path(folder).iterdir():
        match = re.search(r"(\d+)$", path.stem)
        if match and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            paths[int(match.group(1))] = path

    def read(index: int) -> np.ndarray | None:
        if index not in paths:
            return None
        return io.read_image(paths[index]).mean(axis=2) > 0.5

    return read


# --------------------------------------------------------------------------- command line


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "-" if np.isnan(value) else f"{value:.3f}"
    return str(value)


def json_safe(value):
    """Copy of `value` that is valid JSON: NaN -> null, +/-inf -> "inf" / "-inf" (strings)."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return float(value)
    return value


def print_table(results: dict[str, dict], columns: list[str]) -> None:
    width = max(len(name) for name in results) + 2
    print("method".ljust(width) + "".join(c.rjust(14) for c in columns))
    for name, row in results.items():
        if "error" in row:
            print(name.ljust(width) + f"  ({row['error']})")
        else:
            print(name.ljust(width) + "".join(_fmt(row.get(c)).rjust(14) for c in columns))


def _region(text: str | None, shape: tuple[int, int]) -> np.ndarray | None:
    if text is None:
        return None
    height, width = shape
    try:
        x0, y0, x1, y1 = (int(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"--region must be four integers x0,y0,x1,y1, got {text!r}") from None
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(
            f"--region {text} is empty or outside the {width} x {height} image "
            "(need 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)"
        )
    region = np.zeros(shape, bool)
    region[y0:y1, x0:x1] = True
    return region


def cmd_slides(args: argparse.Namespace) -> dict:
    info = io.video_info(args.video)
    fps = info.fps or 30.0
    step = args.step or max(1, round(fps / 2))
    truth = read_changes(args.truth)
    tolerance = round(args.tolerance * fps)
    from chalkboard_capture.slides.detect import extract_slides

    params = {}
    if "min_frames" in inspect.signature(extract_slides).parameters:
        params["min_frames"] = round(args.min_duration * fps)  # same rule as the `slides` command
    try:
        result = evaluate_slides(io.iter_frames(args.video, step=step), truth, tolerance, **params)
    except NotImplementedError:
        print(f"Stage 1 is {NOT_IMPLEMENTED} in this checkout.")
        return {"error": NOT_IMPLEMENTED}
    print(f"{result['slides']} slides, {len(result['detected'])} detected changes, {len(truth)} in the ground truth")
    print(f"tolerance {args.tolerance:.1f} s ({tolerance} frames)")
    print(f"precision {result['precision']:.3f}   recall {result['recall']:.3f}   F1 {result['f1']:.3f}")
    return result


def cmd_masks(args: argparse.Namespace) -> dict:
    fns, results = _mask_fns(args)
    if args.truth:
        reference = truth_masks(args.truth)
        print(f"reference: ground-truth masks in {args.truth}")
    elif args.reference in fns:
        reference = args.reference
        print(f"reference: {args.reference} (no ground truth: agreement with it, not accuracy)")
    else:
        print(f"reference {args.reference!r} is not available, only area and speed are reported")
        reference = lambda index: None  # noqa: E731
    frames = io.iter_frames(args.video, step=args.step, start=args.start, stop=args.stop)
    if fns:
        results.update(evaluate_masks(frames, fns, reference))
    print_table(results, ["frames", "warmup", "scored", "iou", "precision", "recall", "f1", "area", "ms_per_frame"])
    return results


def cmd_video(args: argparse.Namespace) -> dict:
    reference = io.read_image(args.reference)
    try:
        region = _region(args.region, reference.shape[:2])
    except ValueError as error:
        raise SystemExit(f"error: {error}") from None
    fns, results = _mask_fns(args)
    fns["no mask"] = lambda frame: np.zeros(frame.shape[:2], bool)
    frames = io.iter_frames(args.video, step=args.step, start=args.start, stop=args.stop)
    results.update(evaluate_reconstruction(frames, fns, reference, region))
    print_table(results, ["frames", "recovered", "psnr", "ssim"])
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="chalkboard_capture.eval.evaluate")
    parser.add_argument("--json", help="also write the results to this JSON file")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("slides", help="Stage 1: slide-change precision / recall")
    p.add_argument("video")
    p.add_argument("truth", help="text file, one slide-change frame index per line")
    p.add_argument("--step", type=int, default=0, help="one frame out of N (default: 0.5 s)")
    p.add_argument("--tolerance", type=float, default=1.0, help="matching tolerance in seconds")
    p.add_argument("--min-duration", type=float, default=2.0, help="shorter segments are dropped (seconds)")
    p.set_defaults(func=cmd_slides)

    def video_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--methods", nargs="+", default=list(MASK_METHODS), choices=MASK_METHODS)
        p.add_argument("--step", type=int, default=5, help="one frame out of N")
        p.add_argument("--start", type=int, default=0, help="first frame index")
        p.add_argument("--stop", type=int, default=None, help="frame index to stop before")

    p = sub.add_parser("masks", help="Stage 3: classical masks vs neural baseline / ground truth")
    p.add_argument("video")
    p.add_argument("--truth", help="folder of ground-truth masks named by frame index")
    p.add_argument("--reference", default="baseline", help="method used as reference without --truth")
    video_options(p)
    p.set_defaults(func=cmd_masks)

    p = sub.add_parser("video", help="Stage 3: rebuilt board vs instructor-free reference")
    p.add_argument("video")
    p.add_argument("reference", help="image with the same framing and nobody in front")
    p.add_argument("--region", help="board area x0,y0,x1,y1 in pixels (default: whole image)")
    video_options(p)
    p.set_defaults(func=cmd_video)

    args = parser.parse_args(argv)
    result = args.func(args)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(json_safe(result), indent=2, allow_nan=False))
        print(f"written {args.json}")


if __name__ == "__main__":
    main()
