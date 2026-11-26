"""Replay two real clips from frame zero; run from the repository root."""

import argparse
import csv
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.video.accumulate import BoardAccumulator
from chalkboard_capture.video.mask import OfflineInstructorMasker
from compare_real_masks import DATA, VIDEOS, stem


ROOT = Path("outputs/stage3/board_accumulation/real_video")
REVIEW = {"clipB": (450, 1050, 1200, 1350, 1500, 2250), "short": (1750, 2250, 2500, 3500)}
PINK = (255, 0, 255)

# Five bitmap columns per glyph; bit zero is the top row of the report label.
FONT = dict(zip(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ./:-|()",
    ("7e0909097e", "7f49494936", "3e41414122", "7f4141221c", "7f49494941",
     "7f09090901", "3e4141497a", "7f0808087f", "00417f4100", "2040413f01",
     "7f08142241", "7f40404040", "7f020c027f", "7f0408107f", "3e4141413e",
     "7f09090906", "3e4151215e", "7f09192946", "2649494932", "01017f0101",
     "3f4040403f", "1f2040201f", "7f2018207f", "6314081463", "0304780403",
     "6151494543", "3e4549513e", "00427f4000", "6249515146", "2241494936",
     "1814127f10", "2745454539", "3c4a494930", "0171090503", "3649494936",
     "064949291e", "0000000000", "0060600000", "2010080402", "0036360000",
     "0808080808", "00007f0000", "001c224100", "0041221c00"), strict=True))


def decode(key):
    path = DATA / VIDEOS[key]
    info = io.video_info(path)
    factor = info.width // 640
    if (info.width, info.height) != (640 * factor, 360 * factor):
        raise ValueError(f"Unexpected geometry: {info}")
    grid = np.empty((len(range(0, info.frame_count, 5)), 360, 640, 3), np.uint8)
    count = 0
    for i, frame in io.iter_frames(path, step=5):
        if i != count * 5:
            raise ValueError(f"Unexpected decoded frame {i}")
        grid[count] = np.rint(frame[::factor, ::factor] * 255)
        count += 1
    if count != len(grid):
        raise ValueError(f"Decoded {count} of {len(grid)} scheduled frames")
    return info, grid


def replay(info, grid, selected, preset, folder):
    def reader(i):
        if i % 5 or not 0 <= i < info.frame_count:
            raise ValueError(f"Off-grid read: {i}")
        return i, grid[i // 5].astype(np.float32) / 255

    detector = OfflineInstructorMasker(reader, fps=info.fps, frame_count=info.frame_count,
                                      processing_size=(640, 360), step=5, preset=preset,
                                      scene_boundaries=[])
    acc = BoardAccumulator()
    last = np.full((360, 640), -1, np.int32)
    shots = {}
    for i in range(0, info.frame_count, 5):
        _, frame = reader(i)
        mask = detector.mask_frame(i, frame)
        acc.update(frame, mask)
        last[~mask] = i // 5
        if i in selected:
            assert acc.board is not None and acc.known is not None
            shots[i] = acc.board.copy(), acc.known.copy(), mask.copy(), last.copy()

    # Validate saved copies after all later updates against independent source indices.
    for i, (board, known, mask, at) in shots.items():
        np.testing.assert_array_equal(known, at >= 0)
        y, x = np.nonzero(known)
        np.testing.assert_array_equal(board[y, x], grid[at[y, x], y, x].astype(np.float32) / 255)
        np.testing.assert_equal(board[~known], 0)
        np.savez_compressed(folder / f"{stem(i, info.fps)}_{preset}.npz",
                            board=board, known=known, mask=mask, last_source_frame=at * 5)
    return shots


def tile(rgb, label):
    bar = np.full((36, rgb.shape[1], 3), 34, np.uint8)
    for i, char in enumerate(label.upper()):
        columns = np.frombuffer(bytes.fromhex(FONT[char]), np.uint8)
        ink = ((columns >> np.arange(7)[:, None]) & 1).astype(bool)
        x = 8 + 12 * i
        bar[10:24, x:x + 10][ink.repeat(2, axis=0).repeat(2, axis=1)] = 255
    return np.vstack((bar, rgb))


def save(path, rgb):
    io.write_image(path, rgb.astype(np.float32) / 255)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    pages = []
    thumbs = []
    with (out / "measurements.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "frame", "seconds", "preset", "masked", "unknown", "held_from_earlier"])
        for key, selected in REVIEW.items():
            folder = out / key
            folder.mkdir()
            info, grid = decode(key)
            if not set(selected).issubset(range(0, info.frame_count, 5)):
                raise ValueError("Review points do not match the original step-5 grid")
            shots = {p: replay(info, grid, selected, p, folder) for p in ("P1", "P3")}
            for i in selected:
                frame = grid[i // 5]
                rows = []
                name = stem(i, info.fps)
                for p in shots:
                    board, known, mask, _ = shots[p][i]
                    overlay = frame.copy()
                    overlay[mask] = .55 * frame[mask] + np.array([114.75, 0, 0])
                    display = np.rint(255 * board).astype(np.uint8)
                    display[~known] = PINK
                    unknown = np.zeros_like(frame)
                    unknown[~known] = PINK
                    n = int((~known).sum())
                    writer.writerow([key, i, i / info.fps, p, int(mask.sum()), n, int((known & mask).sum())])
                    rows.append(np.hstack([tile(frame, f"{key} / f{i} / {i/info.fps:.3f}s - original"),
                                           tile(overlay, f"{p} instructor mask - red"),
                                           tile(display, f"{p} board - magenta: unknown"),
                                           tile(unknown, f"{p} never observed: {n} pixels")]))
                panel = np.vstack(rows)
                image = folder / f"{name}.png"
                save(image, panel)
                thumb = panel[::2, ::2]
                thumbs.append(tile(thumb, f"{key} / f{i}: original | mask | accumulation | unknown   (P1 above P3)"))
                pages.append(f'<p><a href="{key}/{image.name}">{key} / {name}</a> &nbsp; Snapshots: '
                             + " | ".join(f'<a href="{key}/{name}_{p}.npz">{p}</a>' for p in shots) + "</p>")
            del grid, shots
    save(out / "contact.jpg", np.vstack(thumbs))
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Real board accumulation</title>'
        '<h1>Real board accumulation</h1><p>Full step-5 histories; identical 640 x 360 input panels. '
        'Top: P1 (default). Bottom: P3 (experimental). Magenta means never accepted, not black board. '
        'A known pixel is a past camera observation, not verified board content.</p>'
        '<a href="contact.jpg">Contact sheet</a> | <a href="measurements.csv">Measurements</a>'
        + "".join(pages) + '<img src="contact.jpg" style="max-width:100%" alt="All ten comparisons">')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
