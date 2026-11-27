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


def encode_image(img: np.ndarray, ext: str = ".png", max_side: int | None = None) -> bytes:
    """Encode a float image (RGB or gray) to PNG/JPEG bytes, e.g. to send it to a server.

    With `max_side`, a larger image is first reduced so its longer side is `max_side`.
    """
    out = _to_uint8_bgr(img)
    if max_side is not None and max(out.shape[:2]) > max_side:
        scale = max_side / max(out.shape[:2])
        size = (round(out.shape[1] * scale), round(out.shape[0] * scale))
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(ext, out)
    if not ok:
        raise OSError(f"Cannot encode image as {ext}")
    return data.tobytes()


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


class GridReader:
    """Random access to the frames start, start + step, ... of a video, decoded once, in order.

    For OfflineInstructorMasker, which reads ~20 frames around each processed frame:
    seeking in a video decodes from the previous keyframe, so reopening the file for
    every read is very slow. Here the video is read sequentially, each frame is
    reduced to `size` = (width, height) by nearest-neighbor indexing (the same mapping
    as OfflineInstructorMasker) and kept as uint8, only within a sliding window of
    `keep` frames behind the furthest frame read (about 80 MB for 120 frames at
    640 x 360). Frames before the window cannot be read again.

    A request past the real end of the video (the frame count reported by OpenCV can
    be too large) returns the last frame with the requested index.
    """

    def __init__(self, path: str | Path, step: int, size: tuple[int, int], start: int = 0, keep: int = 160):
        if step < 1 or keep < 1:
            raise ValueError("step and keep must be >= 1")
        self.step, self.start, self.keep = step, start, keep
        self.size = (int(size[0]), int(size[1]))
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        if start:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self._next = start          # next frame index of the capture
        self._frames: dict[int, np.ndarray] = {}
        self._last: int | None = None   # last grid index decoded
        self._ended = False
        self._map: tuple[np.ndarray, np.ndarray] | None = None

    def _reduce(self, bgr: np.ndarray) -> np.ndarray:
        if self._map is None:
            width, height = self.size
            y = np.arange(height, dtype=np.int64) * bgr.shape[0] // height
            x = np.arange(width, dtype=np.int64) * bgr.shape[1] // width
            self._map = (y[:, None], x[None, :])
        return np.ascontiguousarray(bgr[self._map][..., ::-1])  # BGR -> RGB, uint8

    def _advance(self) -> bool:
        """Decode the next grid frame; False at the end of the video."""
        while not self._ended:
            on_grid = (self._next - self.start) % self.step == 0
            if on_grid:
                ok, frame = self._cap.read()
            else:
                ok, frame = self._cap.grab(), None
            if not ok:
                self._ended = True
                self._cap.release()
                return False
            index = self._next
            self._next += 1
            if on_grid:
                self._frames[index] = self._reduce(frame)
                self._last = index
                for old in [i for i in self._frames if i < index - self.keep * self.step]:
                    del self._frames[old]
                return True
        return False

    def __call__(self, index: int) -> tuple[int, np.ndarray]:
        if index < self.start or (index - self.start) % self.step:
            raise ValueError(f"frame {index} is not on the grid start={self.start}, step={self.step}")
        while (self._last is None or self._last < index) and self._advance():
            pass
        if index in self._frames:
            frame = self._frames[index]
        elif self._ended and self._last is not None and index > self._last:
            frame = self._frames[self._last]
        else:
            raise ValueError(f"frame {index} is no longer kept (window of {self.keep} frames)")
        return index, frame.astype(np.float32) / 255.0

    def close(self) -> None:
        self._cap.release()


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


def display_scale(shape: tuple[int, ...], max_size: tuple[int, int] = (1280, 800)) -> float:
    """Factor (<= 1) that fits an image of `shape` into max_size = (width, height) on screen."""
    height, width = shape[:2]
    return min(1.0, max_size[0] / width, max_size[1] / height)


def select_points(img: np.ndarray, n: int = 4, title: str = "select the 4 board corners",
                  max_size: tuple[int, int] = (1280, 800)) -> np.ndarray | None:
    """Let the user click `n` points on the image. Returns (n, 2) (x, y) in image pixels.

    Left click: add a point. Right click or Backspace: remove the last one.
    Enter or Space: accept (once n points are set). Esc, q or closing the window: cancel (None).
    Without a display (SSH, CI, headless OpenCV) a message is printed and None is returned.
    Large photos are shown reduced; the clicks are mapped back to full resolution.
    """
    scale = display_scale(img.shape, max_size)
    base = _to_uint8_bgr(img)
    if scale < 1:
        size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
        base = cv2.resize(base, size, interpolation=cv2.INTER_AREA)
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    points: list[tuple[int, int]] = []     # in display pixels

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    try:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        # No screen (SSH, CI, opencv-python-headless): nobody can click, so behave
        # like a cancel instead of crashing; the caller keeps the photo as it is.
        print("no display available: cannot open the window to click the corners")
        return None
    cv2.setMouseCallback(title, on_mouse)
    try:
        while True:
            # Redraw: the points, the polygon through them, and a short help line.
            view = base.copy()
            if len(points) > 1:
                closed = len(points) == n
                cv2.polylines(view, [np.array(points, np.int32)], closed, (0, 0, 255), 2)
            for k, p in enumerate(points):
                cv2.circle(view, p, 6, (0, 255, 255), -1)
                cv2.putText(view, str(k + 1), (p[0] + 8, p[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            help_text = (f"click {n - len(points)} more corner(s)" if len(points) < n
                         else "Enter: accept   right click: undo") + "   Esc: cancel"
            cv2.putText(view, help_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, help_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1 or key in (27, ord("q")):
                return None                          # window closed or cancelled
            if key == 8 and points:                  # Backspace
                points.pop()
            if key in (13, 32) and len(points) == n:  # Enter / Space
                # Display pixel (x, y) shows the full-resolution area around x / scale.
                return (np.array(points, np.float64) + 0.5) / scale - 0.5
    finally:
        cv2.destroyWindow(title)


def write_pdf(path: str | Path, images: Iterable[np.ndarray], quality: int = 92, dpi: float = 96.0) -> int:
    """Write images to a PDF, one image per page (page size = image size at `dpi`).

    Each image is JPEG-encoded and embedded as-is (DCTDecode): no extra dependency.
    Returns the number of pages.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = []
    for img in images:
        ok, jpg = cv2.imencode(".jpg", _to_uint8_bgr(img), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError("JPEG encoding failed")
        h, w = img.shape[:2]
        pages.append((jpg.tobytes(), w, h, img.ndim == 3))
    if not pages:
        raise ValueError("no image to write")

    # Object numbers: 1 catalog, 2 page tree, then 3 objects per page (page, image, content).
    objects: list[bytes] = []
    kids = " ".join(f"{3 + 3 * k} 0 R" for k in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    scale = 72.0 / dpi
    for k, (jpg, w, h, color) in enumerate(pages):
        page_id, img_id, content_id = 3 + 3 * k, 4 + 3 * k, 5 + 3 * k
        pw, ph = w * scale, h * scale
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2f} {ph:.2f}] "
            f"/Resources << /XObject << /Im0 {img_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        colorspace = "/DeviceRGB" if color else "/DeviceGray"
        objects.append(
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {colorspace} "
            f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >>\nstream\n".encode()
            + jpg + b"\nendstream"
        )
        draw = f"q {pw:.2f} 0 0 {ph:.2f} 0 0 cm /Im0 Do Q".encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(draw) + draw + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return len(pages)


def show(img: np.ndarray, title: str = "image", wait: int = 0) -> int:
    """Display an image (debug helper). Returns the pressed key code."""
    cv2.imshow(title, _to_uint8_bgr(img))
    return cv2.waitKey(wait)
