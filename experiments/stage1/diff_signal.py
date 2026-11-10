"""Compute the frame-difference signal of a slide recording, to choose the Stage 1 threshold.

    python experiments/stage1/diff_signal.py data/slides/test_image_processing.mp4 --step 12

Saves <video>.signal.csv (frame, time, changed_ratio, mean_diff) next to the video
and prints the highest peaks.
"""

import argparse
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.core.color import rgb_to_gray

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--step", type=int, default=12)
ap.add_argument("--scale", type=int, default=4)
ap.add_argument("--pixel-threshold", type=float, default=0.1)
args = ap.parse_args()

fps = io.video_info(args.video).fps
rows, prev = [], None
for idx, frame in io.iter_frames(args.video, step=args.step):
    g = rgb_to_gray(frame[:: args.scale, :: args.scale])
    if prev is not None:
        d = np.abs(g - prev)
        rows.append((idx, idx / fps, float((d > args.pixel_threshold).mean()), float(d.mean())))
    prev = g

sig = np.array(rows)
out = Path(args.video).with_suffix(".signal.csv")
np.savetxt(out, sig, delimiter=",", header="frame,time_s,changed_ratio,mean_diff", fmt=["%d", "%.2f", "%.5f", "%.5f"])
print(f"{len(sig)} samples -> {out}")
for r in sig[np.argsort(-sig[:, 2])][:30]:
    print(f"frame {int(r[0]):6d}  t={r[1]:7.1f}s  changed={r[2]*100:6.2f}%  mean={r[3]:.4f}")
