"""Quality of the rebuilt board with each instructor mask, on sequences with a known clean board.

    PYTHONPATH=. python experiments/jeongwon/evaluate_reconstruction.py \
        [--data outputs/stage3/synthetic] [--output outputs/stage3/reconstruction] [--step 5]

The data comes from experiments/jiwon/generate_synthetic_lecture*.py: every frame has the
clean board behind the instructor, so the rebuilt board can be scored exactly.

For every method the frames go through BoardAccumulator, and after each frame the current
board (never-seen pixels filled as the pipeline does) is compared with the clean board of
that frame:

    psnr, ssim   mean over the evaluated frames: how good the board is at any moment
    final_psnr, final_ssim, recovered   after the last frame

Methods: "truth" (true masks: the best any mask can do), the classical presets P1 and P3,
"baseline" (DeepLabV3) and "no mask" (the raw video, the score to beat).
Writes results.json and one image per scenario (clean | video frame | board of each method).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jiwon"))

from evaluate_synthetic_masks import ScenarioData  # noqa: E402

from chalkboard_capture import io  # noqa: E402
from chalkboard_capture.eval import metrics  # noqa: E402
from chalkboard_capture.eval.evaluate import json_safe  # noqa: E402
from chalkboard_capture.video.accumulate import BoardAccumulator  # noqa: E402
from chalkboard_capture.video.mask import OfflineInstructorMasker  # noqa: E402
from chalkboard_capture.video.pipeline import fill_unknown  # noqa: E402

CLASSICAL = ("P1", "P3")


def evaluate(data: ScenarioData, methods: dict, step: int) -> tuple[dict, dict]:
    """Run every method over one scenario. Returns (rows, picture tiles)."""
    seq = data.seq
    indices = list(range(0, seq.frame_count, step))
    # The picture is taken where the instructor hides most of the board (the last such
    # frame: by then a mask that loses a standing instructor has let him into the board).
    areas = [int(data.gt[i].sum()) for i in indices]
    shot = max(zip(areas, indices))[1]
    accs = {name: BoardAccumulator() for name in methods}
    scores = {name: {"psnr": [], "ssim": []} for name in methods}
    tiles: dict[str, np.ndarray] = {}
    for index in indices:
        frame, truth, clean = seq.frame(index), data.gt[index], data.clean_frame(index)
        for name, fn in methods.items():
            mask = truth if fn is None else fn(index, frame)
            accs[name].update(frame, mask)
            board = fill_unknown(accs[name].board, accs[name].known)
            scores[name]["psnr"].append(metrics.psnr(board, clean))
            scores[name]["ssim"].append(metrics.ssim(board, clean))
            if index == shot:
                tiles[name] = board.copy()
        if index == shot:
            tiles["clean"], tiles["frame"] = clean, frame
    rows = {}
    for name, acc in accs.items():
        psnr = np.array(scores[name]["psnr"])
        rows[name] = {
            "frames": len(indices),
            "psnr": float(psnr[np.isfinite(psnr)].mean()) if np.isfinite(psnr).any() else float("inf"),
            "ssim": float(np.mean(scores[name]["ssim"])),
            "final_psnr": scores[name]["psnr"][-1],
            "final_ssim": scores[name]["ssim"][-1],
            "recovered": metrics.recovered_area(acc.known),
        }
    return rows, {"index": shot, **tiles}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("outputs/stage3/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/reconstruction"))
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--no-baseline", action="store_true", help="skip DeepLabV3 (no PyTorch needed)")
    args = parser.parse_args(argv)

    baseline = None
    if not args.no_baseline:
        from chalkboard_capture.baseline.segment import PersonSegmenter

        baseline = PersonSegmenter()
    scenarios = args.scenarios or sorted(p.name for p in args.data.iterdir() if (p / "metadata.json").exists())
    args.output.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for scenario in scenarios:
        data = ScenarioData(args.data / scenario)
        seq = data.seq
        methods: dict = {"truth": None}
        for preset in CLASSICAL:
            masker = OfflineInstructorMasker(seq.frame_reader, fps=seq.fps, frame_count=seq.frame_count,
                                             step=args.step, preset=preset, processing_size=(seq.width, seq.height))
            methods[preset] = masker.mask_frame
        if baseline is not None:
            methods["baseline"] = lambda index, frame: baseline(frame)
        methods["no mask"] = lambda index, frame: np.zeros(frame.shape[:2], bool)
        rows, tiles = evaluate(data, methods, args.step)
        results[scenario] = rows
        for name, r in rows.items():
            print(f"{scenario:28s} {name:9s} PSNR {r['psnr']:6.2f} dB  SSIM {r['ssim']:.4f}  "
                  f"final {r['final_psnr']:6.2f} dB / {r['final_ssim']:.4f}  recovered {r['recovered']:.3f}", flush=True)
        order = ["clean", "frame", *methods]
        io.write_image(args.output / f"{scenario}.png", np.concatenate([tiles[k] for k in order], axis=1))
        results[scenario]["_image"] = {"frame": tiles["index"], "tiles": order}
    out = args.output / "results.json"
    out.write_text(json.dumps(json_safe({"step": args.step, "scenarios": results}), indent=2, allow_nan=False))
    print(f"written {out}")


if __name__ == "__main__":
    main()
