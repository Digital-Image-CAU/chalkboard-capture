"""The three processing jobs of the website, one function per stage.

Each runner reads the input in `folder`, writes its outputs to `folder/out/`
(`<k>.png`, optional `slides.pdf`, optional `<k>.txt`) and returns the result
stored with the job: the list of output items and some statistics for the dev
page. `progress(x)` is called with x in [0, 1].
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np

from chalkboard_capture import io

Progress = Callable[[float], None]


def _track(frames: Iterable[tuple[int, np.ndarray]], total: int, progress: Progress,
           start: float = 0.0, span: float = 1.0) -> Iterator[tuple[int, np.ndarray]]:
    for idx, frame in frames:
        progress(start + span * min(idx / max(total, 1), 1.0))
        yield idx, frame


def _video_info(video: Path) -> io.VideoInfo:
    info = io.video_info(video)
    if info.frame_count <= 0 or info.fps <= 0:
        raise ValueError("This file is not a readable video.")
    return info


def _write_items(folder: Path, images: list[np.ndarray], labels: list[dict], pdf: bool) -> list[dict]:
    out = folder / "out"
    items = []
    for k, (img, label) in enumerate(zip(images, labels, strict=True)):
        io.write_image(out / f"{k}.png", img)
        items.append({"index": k, **label})
    if pdf and images:
        io.write_pdf(out / "slides.pdf", images)
    return items


def _ocr(folder: Path, images: list[np.ndarray], items: list[dict], enabled: bool) -> dict:
    """Transcribe the outputs when asked and a model is configured. Never fails the job."""
    if not enabled:
        return {"ocr": "off"}
    from chalkboard_capture import ocr

    config = ocr.OcrConfig.from_env()
    if config is None:
        return {"ocr": "not configured"}
    start, read = time.perf_counter(), 0
    for img, item in zip(images, items, strict=True):
        text = ocr.read_text(img, config)
        if text is None:
            break
        (folder / "out" / f"{item['index']}.txt").write_text(text + "\n", encoding="utf-8")
        item["text"] = text
        read += 1
    return {"ocr": f"{read}/{len(images)}", "ocr_seconds": round(time.perf_counter() - start, 1)}


# --------------------------------------------------------------------------- Stage 1


def run_slides(folder: Path, video: Path, params: dict, progress: Progress) -> dict:
    from chalkboard_capture.slides.detect import extract_slides

    info = _video_info(video)
    step = max(1, round(info.fps / 2))  # one sample every 0.5 s
    frames = _track(io.iter_frames(video, step=step), info.frame_count, progress, 0, 0.95)
    slides = extract_slides(frames, min_frames=round(2 * info.fps))
    if not slides:
        raise ValueError("No slide found in this video.")
    labels = [{"label": f"Slide {k + 1}", "start_s": round(s.start / info.fps, 1),
               "end_s": round(s.end / info.fps, 1)} for k, s in enumerate(slides)]
    images = [s.image for s in slides]
    items = _write_items(folder, images, labels, pdf=True)
    stats = _ocr(folder, images, items, params.get("ocr", False))
    return {"items": items, "pdf": True, "stats": {
        "duration_s": round(info.frame_count / info.fps, 1), "resolution": f"{info.width}x{info.height}",
        "frames_read": math.ceil(info.frame_count / step), "step": step, "outputs": len(items), **stats}}


# --------------------------------------------------------------------------- Stage 2


def detect_corners(photo: Path) -> dict:
    """Suggested board corners for the corner editor (None when not found)."""
    from chalkboard_capture.board.rectify import detect_board

    img = io.read_image(photo)
    start = time.perf_counter()
    corners = detect_board(img)
    return {
        "width": img.shape[1], "height": img.shape[0],
        "corners": None if corners is None else np.round(corners, 1).tolist(),
        "detect_seconds": round(time.perf_counter() - start, 2),
    }


def run_board(folder: Path, photo: Path, params: dict, progress: Progress) -> dict:
    from chalkboard_capture.board.enhance import enhance_board
    from chalkboard_capture.board.rectify import rectify

    img = io.read_image(photo)
    progress(0.1)
    corners = params.get("corners")
    rectified = False
    if corners is not None:
        try:
            img = rectify(img, np.asarray(corners, np.float64))
            rectified = True
        except ValueError as error:  # impossible corners: keep the photo
            raise ValueError(f"These corners cannot be used ({error}).") from None
    progress(0.6)
    enhanced = enhance_board(img)
    progress(0.8)
    binary = enhance_board(img, binarize=True)
    labels = [{"label": "Enhanced board"}, {"label": "Black and white"}]
    images = [enhanced, binary]
    items = _write_items(folder, images, labels, pdf=True)
    stats = _ocr(folder, images[:1], items[:1], params.get("ocr", False))
    return {"items": items, "pdf": True, "stats": {
        "resolution": f"{img.shape[1]}x{img.shape[0]}", "rectified": rectified,
        "corners_source": params.get("corners_source", "none"), **stats}}


# --------------------------------------------------------------------------- Stage 3


def run_video(folder: Path, video: Path, params: dict, progress: Progress, max_frames: int) -> dict:
    from chalkboard_capture.eval.evaluate import make_mask_fn
    from chalkboard_capture.video.pipeline import process_video

    info = _video_info(video)
    # Process at most `max_frames` frames: the step grows with the duration (the
    # server has 2 cores), never below 5 (consecutive frames are nearly identical).
    step = max(5, math.ceil(info.frame_count / max_frames))
    mask = params.get("mask", "offline")
    preset = params.get("preset", "P1")
    mask_fn = make_mask_fn(mask, video, step=step, preset=preset)
    frames = _track(io.iter_frames(video, step=step), info.frame_count, progress, 0, 0.95)
    start = time.perf_counter()
    # Writing must stay 20 s on the board for its disappearance to count as an
    # erasure: instructor ghosts the mask missed do not create extra boards.
    keyframes = process_video(frames, mask_fn=mask_fn, min_age=round(20 * info.fps))
    seconds = time.perf_counter() - start
    if not keyframes:
        raise ValueError("No board content found in this video.")
    labels = [{"label": f"Board {k + 1}", "start_s": round(idx / info.fps, 1)}
              for k, (idx, _) in enumerate(keyframes)]
    images = [img for _, img in keyframes]
    items = _write_items(folder, images, labels, pdf=True)
    stats = _ocr(folder, images, items, params.get("ocr", False))
    processed = math.ceil(info.frame_count / step)
    return {"items": items, "pdf": True, "stats": {
        "duration_s": round(info.frame_count / info.fps, 1), "resolution": f"{info.width}x{info.height}",
        "mask": mask if mask != "offline" else f"offline {preset}", "step": step, "frames_processed": processed,
        "seconds_per_frame": round(seconds / max(processed, 1), 3), "outputs": len(items), **stats}}
