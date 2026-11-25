"""Full-history real-video experiment. Run from the repository root (see --help)."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.video.mask import OfflineInstructorMasker


ROOT = Path("outputs/stage3/mask_refinement/real_video")
DATA = Path("data/stage3")
VIDEOS = {
    "clipB": "accessmath/clips/clipB_writing.mp4",
    "clipA": "accessmath/clips/clipA_static_board.mp4",
    "short": "lecturemath/chalk_short_spring_2B-uTNvJCb0.mp4",
    "long": "lecturemath/chalk_long_matrix_inverse_0nRtui_rJnU.mp4",
}
REVIEW = {
    "clipB": [0, 150, 300, 425, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1800, 2100, 2250, 2395],
    "clipA": [0, 140, 155, 215, 260, 425, 500, 600, 900, 1500, 1555],
    "short": [0, 250, 625, 1000, 1375, 1750, 2250, 2500, 2750, 3250, 3500],
    "long": [0, 5, 410, 1800, 5095, 8390, 12885, 18880, 19180, 19480, 21580, 21650],
}
ABSENT = {"clipB": {450, 600, 750, 1500}, "clipA": {260, 600, 750, 900, 1050, 1200, 1350, 1555}}
# Review coordinates at 640x360, exclusive right/bottom. Only score visible
# writing rectangles; their blank spaces are not stroke annotations.
WRITING = {"clipB": {1500: (155, 205, 250, 234), 2250: (253, 252, 329, 299)}}


def stem(i, fps):
    return f"f{i:06d}_t{i/fps:010.3f}s"


def prepare(key, out):
    path = DATA / VIDEOS[key]
    info = io.video_info(path)
    factor = info.width // 640
    if (info.width, info.height) != (640*factor, 360*factor):
        raise ValueError("Source needs a verified nearest-neighbor sampling map")
    out.mkdir(parents=True, exist_ok=False)
    n = len(range(0, info.frame_count, 5))
    grid = np.lib.format.open_memmap(out / "grid.npy", "w+", np.uint8, (n, 360, 640, 3))
    jumps, prev, count = [], None, 0
    for i, frame in io.iter_frames(path, step=5):
        if i != count * 5:
            raise RuntimeError("Unexpected source index")
        small = frame[::factor, ::factor]
        grid[count] = np.rint(255*small).astype(np.uint8)
        thumb = small[::8, ::8].copy()
        if prev is not None:
            delta = float(np.abs(thumb-prev).mean())
            if delta > .065:
                jumps.append((i, delta))
        prev = thumb
        io.write_image(out / "original" / (stem(i, info.fps)+".png"), small)
        count += 1
    if count != n:
        raise RuntimeError(f"Decoded {count} of {n}")
    grid.flush()
    (out / "source.json").write_text(json.dumps(dict(path=str(path), **asdict(info), jumps=jumps,
        boundaries=[1, 1130, 1132, 1545, 1546] if key == "long" else [], detector_sha256=sha256(
            Path("chalkboard_capture/video/mask.py").read_bytes()).hexdigest()), indent=2))


def worker(key, preset, out):
    meta = json.loads((out / "source.json").read_text())
    grid = np.load(out / "grid.npy", mmap_mode="r")
    def reader(i):
        if i % 5:
            raise ValueError("Off-grid read")
        return i, grid[i//5].astype(np.float32)/255
    masker = OfflineInstructorMasker(reader, fps=meta["fps"], frame_count=meta["frame_count"],
        processing_size=(640, 360), step=5, preset=preset, scene_boundaries=meta["boundaries"])
    folder = out / preset
    folder.mkdir(exist_ok=False)
    with (folder / "measurements.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "seconds", "mask_pixels", "call_ms"])
        for i in range(0, meta["frame_count"], 5):
            _, frame = reader(i)
            t = perf_counter()
            mask = masker.mask_frame(i, frame)
            elapsed = perf_counter()-t
            name = stem(i, meta["fps"])+".png"
            io.write_image(folder / "mask" / name, mask)
            overlay = frame.copy()
            overlay[mask] = frame[mask]*.55 + np.array([.45, 0, 0], np.float32)
            io.write_image(folder / "overlay" / name, overlay)
            w.writerow([i, i/meta["fps"], int(mask.sum()), 1000*elapsed])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (folder / "resources.json").write_text(json.dumps(dict(
        peak_process_MiB=rss/(1048576 if sys.platform == "darwin" else 1024),
        board_state_bytes=sum(a.nbytes for a in masker._board_state) if masker._board_state else 0)))


def compare(key, out):
    meta = json.loads((out / "source.json").read_text())
    tables = []
    for p in ("P1", "P3"):
        with (out/p/"measurements.csv").open() as f:
            tables.append(list(csv.DictReader(f)))
    images = []
    with (out/"frames.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "seconds", "P1_pixels", "P3_pixels", "xor_pixels", "P1_ms", "P3_ms",
                    "verified_absent", "writing_xyxy", "writing_pixels", "P1_roi_pixels", "P3_roi_pixels"])
        for i, a, b in zip(range(0, meta["frame_count"], 5), *tables, strict=True):
            if int(a["frame"]) != i or int(b["frame"]) != i:
                raise RuntimeError("Unpaired index")
            name = stem(i, meta["fps"])+".png"
            masks = [io.read_image(out/p/"mask"/name)[:,:,0] > .5 for p in ("P1", "P3")]
            rect = WRITING.get(key, {}).get(i)
            fields = ["", "", "", ""]
            if rect:
                x,y,r,s = rect
                fields = [str(rect), (r-x)*(s-y), *(int(m[y:s,x:r].sum()) for m in masks)]
            w.writerow([i, a["seconds"], a["mask_pixels"], b["mask_pixels"],
                        np.count_nonzero(masks[0] ^ masks[1]), a["call_ms"], b["call_ms"],
                        int(i in ABSENT.get(key, set())), *fields])
            panel = np.concatenate([io.read_image(out/d/name)[::2, ::2]
                                    for d in ("original", "P1/overlay", "P3/overlay")], axis=1)
            io.write_image(out/"comparison"/name, panel)
            if i in REVIEW[key]:
                images.append(panel[::2, ::2])
    io.write_image(out/"contact.png", np.concatenate(images))
    (out/"grid.npy").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=VIDEOS)
    parser.add_argument("--stage", choices=["prepare", "P1", "P3", "compare", "all"], default="all")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    out = args.output/args.key
    if args.stage == "all":
        for stage in ("prepare", "P1", "P3", "compare"):
            subprocess.run([sys.executable, "-B", __file__, args.key, "--stage", stage,
                            "--output", str(args.output)], check=True)
    elif args.stage == "prepare":
        prepare(args.key, out)
    elif args.stage == "compare":
        compare(args.key, out)
    else:
        worker(args.key, args.stage, out)


if __name__ == "__main__":
    main()
