"""Image and video input/output.

This is the ONLY module of the package allowed to import cv2.

Conventions for everything returned here (and used everywhere in the package):
- images are float32 in [0, 1]
- color images are RGB, shape (H, W, 3); grayscale images are (H, W)
- masks are bool (H, W)
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def _to_float_rgb(img_bgr: np.ndarray) -> np.ndarray:
    img = img_bgr.astype(np.float32) / 255.0
    if img.ndim == 3:
        img = img[..., ::-1]  # BGR -> RGB
    return np.ascontiguousarray(img)


def _to_uint8_bgr(img: np.ndarray) -> np.ndarray:
    img = np.clip(img.astype(np.float32), 0.0, 1.0)
    out = (img * 255.0 + 0.5).astype(np.uint8)
    if out.ndim == 3:
        out = out[..., ::-1]  # RGB -> BGR
    return np.ascontiguousarray(out)


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as float32 RGB (H, W, 3) in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return _to_float_rgb(img)


def write_image(path: str | Path, img: np.ndarray) -> None:
    """Write a float image (RGB or gray) or a bool mask. Parent folders are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), _to_uint8_bgr(img)):
        raise OSError(f"Cannot write image: {path}")


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int


def video_info(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        return VideoInfo(
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def iter_frames(
    path: str | Path,
    step: int = 1,
    start: int = 0,
    stop: int | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) for every `step`-th frame, frames as float32 RGB.

    Frames are read lazily: a long video never has to fit in memory.
    """
    if step < 1:
        raise ValueError("step must be >= 1")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while stop is None or idx < stop:
            if (idx - start) % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, _to_float_rgb(frame)
            elif not cap.grab():  # skip without decoding
                break
            idx += 1
    finally:
        cap.release()


def write_video(path: str | Path, frames: Iterable[np.ndarray], fps: float) -> None:
    """Write float frames (RGB or gray, all the same size) to an .mp4 file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for frame in frames:
            out = _to_uint8_bgr(frame)
            if writer is None:
                h, w = out.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h), isColor=out.ndim == 3)
                if not writer.isOpened():
                    raise OSError(f"Cannot write video: {path}")
            writer.write(out)
    finally:
        if writer is not None:
            writer.release()


def show(img: np.ndarray, title: str = "image", wait: int = 0) -> int:
    """Display an image (debug helper). Returns the pressed key code."""
    cv2.imshow(title, _to_uint8_bgr(img))
    return cv2.waitKey(wait)
