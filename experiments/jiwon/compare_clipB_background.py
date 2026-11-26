"""clipB scout and comparison entry point, reusing compare_background.py."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from chalkboard_capture import io
import compare_background as comparison


INPUT = Path("data/stage3/accessmath/clips/clipB_writing.mp4")
OUTPUT = Path("outputs/stage3/mask/clipB_background_comparison")
SCENES = {
    0: "Initial state: writing is already in progress; its onset is outside the clip",
    140: "Early writing: A has just warmed up; B is not ready",
    150: "Early writing with the instructor in a similar position",
    300: "Writing the first additional text and arrow",
    425: "A/B both ready, near the end of the first writing interval",
    450: "Instructor absent; the changed board is visible",
    600: "Instructor absent after the first writing interval",
    750: "Added writing remains visible; instructor absent",
    900: "Instructor re-enters before writing Row operations",
    1050: "Writing the next phrase",
    1200: "Writing Row operations",
    1350: "Near completion of the phrase, in a similar position",
    1500: "Instructor absent; Row operations is visible",
    1650: "Holding a marker near the blank area before adding lower text",
    1800: "Writing the lower phrase",
    1950: "Writing ROW REDUCED",
    2100: "Near completion of the lower phrase",
    2250: "Torso outside the frame; part of a hand at the left edge and added lower text are visible",
    2395: "Late frame: part of the instructor at the left edge and the final writing",
}


def scout():
    info = io.video_info(INPUT)
    indices = list(range(0, info.frame_count, 150))
    indices.append((info.frame_count - 1) // 5 * 5)
    frames = []
    rows = []
    for index in indices:
        frame = comparison.read_small(INPUT, index)
        io.write_image(OUTPUT / "scout" / f"f{index:04d}.png", frame)
        frames.append(frame[::2, ::2])
        rows.append(dict(source_frame=index, time_s=index / info.fps))
    while len(frames) % 4:
        frames.append(np.zeros_like(frames[0]))
    sheet = np.concatenate([np.concatenate(frames[i:i + 4], axis=1)
                            for i in range(0, len(frames), 4)], axis=0)
    io.write_image(OUTPUT / "scout" / "contact.png", sheet)
    (OUTPUT / "scout" / "indices.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scout", action="store_true")
    args = parser.parse_args()
    if args.scout:
        scout()
        return
    # Fixed after visual scout inspection; rerunning needs no existing outputs.
    selection = dict(
        representatives=list(SCENES), situations=SCENES,
        selection_basis="5-second scout; clip-relative indices on the 5-frame grid",
        limitations="Exact pen-contact boundaries and continuous immobility were not annotated; scenes are visual observations, not segmentation ground truth.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.argv = [sys.argv[0], "--input", str(INPUT), "--output", str(OUTPUT),
                "--representatives", *map(str, selection["representatives"])]
    comparison.main()
    diagnostics = []
    # Rectangles were selected visually, not annotated as stroke ground truth.
    for index, rect in [(750, (160, 210, 235, 229)), (2250, (255, 255, 325, 295))]:
        x0, y0, x1, y1 = rect
        row = dict(frame=index, rectangle_xyxy=rect,
                   scope="Diagnostic rectangle, not ground truth or accuracy")
        for stage in ("raw", "opened", "mask"):
            image = io.read_image(OUTPUT / "C" / f"f{index:04d}" / f"{stage}.png")
            row[stage + "_pixels"] = int((image[y0:y1, x0:x1, 0] > 0.5).sum())
        diagnostics.append(row)
    (OUTPUT / "writing_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
