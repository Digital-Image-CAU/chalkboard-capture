"""Evaluate observed-pixel reconstruction on saved synthetic sequences, at step 5."""

import argparse
import csv
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.video.accumulate import BoardAccumulator
from chalkboard_capture.video.mask import OfflineInstructorMasker
from evaluate_synthetic_masks import ScenarioData


def evaluate(data, method, out):
    seq = data.seq
    acc = BoardAccumulator()
    masker = None if method == "GT" else OfflineInstructorMasker(
        seq.frame_reader, fps=seq.fps, frame_count=seq.frame_count,
        step=5, processing_size=data.shape[::-1], preset=method)
    observable = np.zeros(data.shape, bool)
    last_from_person = np.zeros_like(observable)
    previous_board = None
    rows = []
    for index in range(0, seq.frame_count, 5):
        frame, gt = seq.frame(index), data.gt[index]
        mask = gt if masker is None else masker.mask_frame(index, frame)
        previous_known_occluded = 0 if acc.known is None else np.count_nonzero(acc.known & gt)
        acc.update(frame, mask)
        assert acc.board is not None and acc.known is not None
        observable |= ~gt
        last_from_person[~mask] = gt[~mask]
        if masker is None:
            np.testing.assert_array_equal(acc.known, observable)
            np.testing.assert_array_equal(acc.board[~gt], frame[~gt])

        clean = data.clean_frame(index)
        error = np.abs(acc.board - clean).mean(axis=-1)
        board = data.board_state(data.meta[index]["board_state"])
        delta = np.zeros(data.shape, np.float32) if previous_board is None else (
            board.mean(axis=-1) - previous_board.mean(axis=-1))
        # The saved V1 chalk is brighter than the board. Ignore lighting
        # changes by measuring edits on nominal board states, not video frames.
        row = dict(scenario=data.name, method=method, frame=index, pixels=gt.size,
                   known=int(acc.known.sum()), never_accepted=int((~acc.known).sum()),
                   never_visible=int((~observable).sum()), previously_known_now_occluded=previous_known_occluded,
                   accepted_instructor=int((gt & ~mask).sum()), stored_instructor=int(last_from_person.sum()),
                   known_abs_error_sum=float(error[acc.known].sum(dtype=np.float64)))
        for name, region in (("writing", delta > .05), ("erasing", delta < -.05)):
            visible = region & ~gt
            row[name + "_visible"] = int(visible.sum())
            row[name + "_updated"] = int((visible & ~mask).sum())
        rows.append(row)
        previous_board = board
    io.write_image(out / method / "board.png", acc.board)
    io.write_image(out / method / "known.png", acc.known)
    io.write_image(out / method / "last_from_instructor.png", last_from_person)
    return rows


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("outputs/stage3/board_accumulation"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for path in args.sequences:
        data = ScenarioData(path)
        out = args.output / data.name
        out.mkdir()
        for method in ("GT", "P1", "P3"):
            rows = evaluate(data, method, out)
            write_csv(out / method / "frames.csv", rows)
            known = sum(r["known"] for r in rows)
            summary.append(dict(source=str(path), method=method, frames=len(rows),
                                known_fraction=known / (len(rows)*rows[-1]["pixels"]),
                                known_mae=sum(r["known_abs_error_sum"] for r in rows)/known if known else None,
                                **{k: sum(r[k] for r in rows) for k in
                                   ("accepted_instructor", "writing_visible", "writing_updated",
                                    "erasing_visible", "erasing_updated")},
                                final_unknown=rows[-1]["never_accepted"],
                                final_stored_instructor=rows[-1]["stored_instructor"]))
    write_csv(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
