"""Generate reproducible synthetic lecture data with ground-truth instructor masks.

Run from the repository root:

    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture.py --scenario all
    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture.py --scenario lecture \
        --frames 240 --width 1280 --height 720 --seed 3 --video

Output (default ``outputs/stage3/synthetic/<scenario>/``, ignored by git): frames/, masks/,
board_states/, board_initial.png, board_final.png, metadata.json, frames.csv, preview.png,
report.html and optionally lecture.mp4. Existing non-empty directories are refused unless
``--force`` is given; files are overwritten but never deleted.
"""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from synthetic_lecture import DESCRIPTIONS, SCENARIOS, SyntheticConfig, load_sequence, save_sequence


def _thumbnail(image: np.ndarray, width: int = 320) -> np.ndarray:
    step = max(1, image.shape[1] // width)
    return image[::step, ::step]


def write_preview(directory: Path, count: int = 6) -> Path:
    """Contact sheet: input frame / binary mask / red overlay / ground-truth board."""
    sequence = load_sequence(directory)
    picks = np.unique(np.linspace(0, sequence.frame_count - 1, min(count, sequence.frame_count)).astype(int))
    rows = [[], [], [], []]
    for index in picks:
        frame, mask, board = sequence.frame(index), sequence.mask(index), sequence.board(index)
        overlay = frame.copy()
        overlay[mask] = 0.5 * overlay[mask] + np.array([0.5, 0.0, 0.0], np.float32)
        rows[0].append(_thumbnail(frame))
        rows[1].append(_thumbnail(np.repeat(mask[..., None], 3, axis=2).astype(np.float32)))
        rows[2].append(_thumbnail(overlay))
        rows[3].append(_thumbnail(board))
    sheet = np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)
    path = directory / "preview.png"
    io.write_image(path, sheet)
    return path


def write_report(directory: Path) -> Path:
    """Static HTML overview with English labels (open it in any browser)."""
    sequence = load_sequence(directory)
    meta = sequence.metadata
    config = meta["config"]
    frames = meta["frames"]
    phases, start = [], 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or frames[i]["phase"] != frames[start]["phase"]:
            phases.append((frames[start]["phase"], start, i - 1))
            start = i
    area = [f["mask_area_ratio"] for f in frames]
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>{a}</td><td>{b}</td></tr>" for name, a, b in phases)
    segments = "".join(
        f"<tr><td>{s['board_state']}</td><td>{s['first_frame']}</td><td>{s['last_frame']}</td>"
        f"<td>{s['observable_ratio']:.4f}</td></tr>" for s in meta["board_segments"])
    settings = "".join(f"<tr><td>{escape(k)}</td><td>{escape(str(v))}</td></tr>" for k, v in config.items())
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Synthetic lecture: {escape(meta['scenario'])}</title>
<style>body{{font-family:sans-serif;margin:24px}}table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #bbb;padding:3px 8px;text-align:left}}img{{max-width:100%}}</style>
<h1>Synthetic lecture: {escape(meta['scenario'])}</h1>
<p>{escape(meta['description'])}</p>
<p>Rows of the preview: input frame, ground-truth instructor mask, mask overlay, clean board ground truth.</p>
<img src="preview.png" alt="preview">
<h2>Settings</h2><table>{settings}</table>
<h2>Phases</h2><table><tr><th>Phase</th><th>First frame</th><th>Last frame</th></tr>{rows}</table>
<h2>Board segments</h2>
<p>Observable ratio: fraction of pixels that are unoccluded in at least one frame of the segment.</p>
<table><tr><th>Board state</th><th>First frame</th><th>Last frame</th><th>Observable ratio</th></tr>{segments}</table>
<h2>Mask statistics</h2>
<p>Frames: {len(frames)}; mask area ratio min {min(area):.4f}, mean {float(np.mean(area)):.4f}, max {max(area):.4f};
frames without instructor pixels: {sum(1 for a in area if a == 0)}.</p>
<p>Files: <a href="frames.csv">frames.csv</a>, <a href="metadata.json">metadata.json</a>,
<a href="board_initial.png">board_initial.png</a>, <a href="board_final.png">board_final.png</a>.</p>
</html>
"""
    path = directory / "report.html"
    path.write_text(html)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", nargs="+", default=["all"], choices=("all",) + SCENARIOS)
    parser.add_argument("--frames", type=int, default=120, help="frames per scenario")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--board-style", choices=("chalkboard", "whiteboard"), default="chalkboard")
    parser.add_argument("--noise-sigma", type=float, default=0.003, help="per-frame Gaussian noise std (0 = none)")
    parser.add_argument("--edge-width", type=float, default=1.0, help="silhouette anti-aliasing in pixels (0 = hard)")
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic"))
    parser.add_argument("--video", action="store_true", help="also write lecture.mp4 (lossy; PNGs are the ground truth)")
    parser.add_argument("--force", action="store_true", help="overwrite files in existing non-empty directories")
    args = parser.parse_args()

    config = SyntheticConfig(width=args.width, height=args.height, frame_count=args.frames, fps=args.fps,
                             seed=args.seed, board_style=args.board_style, noise_sigma=args.noise_sigma,
                             edge_width=args.edge_width)
    scenarios = SCENARIOS if "all" in args.scenario else tuple(dict.fromkeys(args.scenario))
    for scenario in scenarios:
        directory = args.output / scenario
        save_sequence(scenario, config, directory, video=args.video, force=args.force)
        write_preview(directory)
        write_report(directory)
        print(f"{scenario:13s} {DESCRIPTIONS[scenario]}\n{'':13s} -> {directory}/report.html")


if __name__ == "__main__":
    main()
