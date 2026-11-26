"""Classical instructor masks and the DeepLabV3 baseline against the same ground truth.

    PYTHONPATH=. python experiments/jeongwon/compare_synthetic_masks.py \
        [--data outputs/stage3/synthetic] [--output outputs/stage3/synthetic_baseline] [--step 5]

The data comes from experiments/jiwon/generate_synthetic_lecture.py (pixel-exact masks).
Per scenario and method: pooled IoU / precision / recall (all pixels of all scored frames
together), mean per-frame IoU, mean mask area and time per frame. Writes results.json and
one comparison image per scenario (frame | truth | each method, errors coloured).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jiwon"))

from synthetic_lecture import load_sequence  # noqa: E402

from chalkboard_capture import io  # noqa: E402
from chalkboard_capture.eval import metrics  # noqa: E402
from chalkboard_capture.video.mask import OfflineInstructorMasker  # noqa: E402

CLASSICAL = ("P1", "P3")


def error_overlay(frame: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Green = correct instructor pixel, red = missed, blue = false alarm."""
    out = 0.45 * frame
    for where, colour in ((pred & truth, (0.1, 0.8, 0.3)), (~pred & truth, (0.95, 0.15, 0.15)),
                          (pred & ~truth, (0.2, 0.45, 1.0))):
        out[where] = 0.35 * out[where] + 0.65 * np.array(colour, np.float32)
    return out.astype(np.float32)


def run(seq, name: str, fn, step: int) -> tuple[dict, dict[int, np.ndarray]]:
    tp = fp = fn_ = 0
    ious, areas, seconds, warmup = [], [], [], 0
    masks = {}
    for index, frame in seq.iter_frames(step=step):
        start = time.perf_counter()
        mask = fn(frame)
        seconds.append(time.perf_counter() - start)
        if mask.all():  # "I do not know yet" answer of the classical maskers
            warmup += 1
            continue
        truth = seq.mask(index)
        tp += int(np.count_nonzero(mask & truth))
        fp += int(np.count_nonzero(mask & ~truth))
        fn_ += int(np.count_nonzero(~mask & truth))
        ious.append(metrics.mask_scores(mask, truth)["iou"])
        areas.append(float(mask.mean()))
        masks[index] = mask
    row = {
        "frames": len(seconds), "warmup": warmup, "scored": len(ious),
        # No scored frame (all warm-up): there is no score, not a perfect one.
        "iou": (tp / (tp + fp + fn_) if tp + fp + fn_ else 1.0) if ious else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn_) if tp + fn_ else None,
        "frame_iou": float(np.mean(ious)) if ious else None,
        "area": float(np.mean(areas)) if areas else None,
        "ms_per_frame": 1000 * float(np.mean(seconds)),
        "tp": tp, "fp": fp, "fn": fn_,
    }
    return row, masks


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("outputs/stage3/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic_baseline"))
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--backbone", default="resnet50")
    args = parser.parse_args(argv)

    from chalkboard_capture.baseline.segment import PersonSegmenter

    baseline = PersonSegmenter(backbone=args.backbone)
    scenarios = args.scenarios or sorted(p.name for p in args.data.iterdir() if (p / "metadata.json").exists())
    args.output.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for scenario in scenarios:
        seq = load_sequence(args.data / scenario)
        fps = float(getattr(seq, "fps", 0) or seq.metadata.get("config", {}).get("fps", 30))
        methods = {
            preset: OfflineInstructorMasker(seq.frame_reader, fps=fps, frame_count=seq.frame_count,
                                            step=args.step, preset=preset,
                                            processing_size=(seq.width, seq.height))
            for preset in CLASSICAL
        }
        methods["baseline"] = baseline
        results[scenario] = {}
        all_masks = {}
        for name, fn in methods.items():
            results[scenario][name], all_masks[name] = run(seq, name, fn, args.step)
            r = results[scenario][name]
            shown = "  ".join(f"{label} {'-' if r[key] is None else format(r[key], '.3f')}"
                              for label, key in (("IoU", "iou"), ("P", "precision"), ("R", "recall")))
            print(f"{scenario:13s} {name:9s} {shown}  {r['scored']} scored  {r['ms_per_frame']:.0f} ms", flush=True)
        # Comparison image at the scored frame where the instructor is largest.
        common = set.intersection(*(set(m) for m in all_masks.values()))
        if common:
            index = max(common, key=lambda i: int(seq.mask(i).sum()))
            frame, truth = seq.frame(index), seq.mask(index)
            tiles = [frame, np.repeat(truth[..., None], 3, axis=2).astype(np.float32)]
            tiles += [error_overlay(frame, all_masks[name][index], truth) for name in methods]
            io.write_image(args.output / f"{scenario}.png", np.concatenate(tiles, axis=1))
            results[scenario]["_image"] = {"frame": index, "tiles": ["frame", "truth", *methods]}
    (args.output / "results.json").write_text(json.dumps({"step": args.step, "scenarios": results}, indent=2))
    print(f"written {args.output / 'results.json'}")


if __name__ == "__main__":
    main()
