"""Real board photographs as backgrounds for synthetic lectures (NumPy only, I/O via io.py).

Every asset is checked against the source/license file that was saved next to it when the team
collected the data (``SOURCES.csv`` for Wikimedia Commons, ``SOURCES.txt`` for AccessMath)
before it is used. Nothing is downloaded.

The board photo is the clean-board ground truth exactly as it is: writing that is already on the
photographed board is fixed board content, not something to be erased. No erased background is
estimated.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from synthetic_board import quantize

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BoardAsset:
    name: str
    path: str  # relative to the repository root
    crop: tuple[int, int, int, int]  # x0, y0, x1, y1 in source pixels (end exclusive)
    kind: str  # "chalkboard" or "whiteboard"
    license: str  # must match the source file entry
    sources_file: str  # SOURCES.csv / SOURCES.txt checked before use
    source_page: str
    redistributable: bool  # False: team-internal testing only
    notes: str

    @property
    def file(self) -> Path:
        return REPO_ROOT / self.path


COMMONS = "data/stage2/commons"
ACCESSMATH = "data/stage2/whiteboard_accessmath"

ASSETS: dict[str, BoardAsset] = {
    a.name: a for a in (
        BoardAsset(
            "chalk_black_sparse", f"{COMMONS}/09_far_small_board_b.jpg", (346, 86, 1920, 971), "chalkboard",
            "CC BY-SA 4.0", f"{COMMONS}/SOURCES.csv",
            "https://commons.wikimedia.org/wiki/File%3AKrak%C3%B3w%2C_Reymonta_4%2C_Wydzia%C5%82_Fizyki%2C_Astronomii_i_"
            "Informatyki_Stosowanej_UJ_przed_przebudow%C4%85_18.jpg",
            True, "Frontal black board with little writing; the glass-block wall on the left is cropped out."),
        BoardAsset(
            "chalk_gray_dense", f"{COMMONS}/01_faint_chalk_frontal_a.jpg", (0, 225, 3200, 2025), "chalkboard",
            "CC BY 4.0", f"{COMMONS}/SOURCES.csv",
            "https://commons.wikimedia.org/wiki/File%3ALavagna_con_il_calcolo_di_un_limite_col_teorema_del_confronto_"
            "%282025%29.jpg",
            True, "Frontal grey board full of faint equations; the wall on the right is cropped out."),
        BoardAsset(
            "chalk_green_wide", f"{COMMONS}/13_green_wide_faint.jpg", (38, 173, 1862, 1199), "chalkboard",
            "CC BY 2.5", f"{COMMONS}/SOURCES.csv", "https://commons.wikimedia.org/wiki/File%3AMath01.jpg",
            True, "Two-panel green board with a middle rail, written in two scripts."),
        BoardAsset(
            "chalk_brown_cc0", f"{COMMONS}/12_old_board_frontal.jpg", (77, 144, 1408, 893), "chalkboard",
            "CC0", f"{COMMONS}/SOURCES.csv",
            "https://commons.wikimedia.org/wiki/File%3AFormulas_on_an_old_blackboard_%28Unsplash%29.jpg",
            True, "Worn brown board with large equations; the pipe and tray at the bottom are cropped out."),
        BoardAsset(
            "whiteboard_accessmath", f"{ACCESSMATH}/01_board_t001s.png", (0, 0, 1920, 1080), "whiteboard",
            "No license stated by the source; team-internal testing only", f"{ACCESSMATH}/SOURCES.txt",
            "https://www.cs.rit.edu/~accessmath/am_videos/lectures/Lecture_01/",
            False, "Real tripod lecture frame (AccessMath Lecture 01, t = 1 s) without the instructor."),
    )
}
DEFAULT_ASSET = "chalk_black_sparse"

# Assets that were inspected and rejected, with the reason (for the asset report).
REJECTED = {
    f"{COMMONS}/02_faint_chalk_frontal_b.jpg": "Near-duplicate of 01 (same board and lighting).",
    f"{COMMONS}/03_angled_glare_crypto.jpg": "Angled view with strong glare.",
    f"{COMMONS}/04_angled_colored_chalk.jpg": "Angled view; signs and wall above the board.",
    f"{COMMONS}/05_angled_lab.jpg": "Board covers a small, steeply angled part of a room.",
    f"{COMMONS}/06_angled_smeared_graph.jpg": "Steep angle; ceiling and wall in view.",
    f"{COMMONS}/07_far_small_board_a.jpg": "Board is small in a wide room shot.",
    f"{COMMONS}/08_angled_room.jpg": "Board is small and angled; room furniture in view.",
    f"{COMMONS}/10_steep_angle_light_stripes.jpg": "Portrait image, steep angle with light stripes.",
    f"{COMMONS}/11_multi_panel_dense.jpg": "Angled multi-panel board; strong perspective.",
    f"{COMMONS}/14_green_closeup_angled.jpg": "Angled close-up; characters are too large for a lecture view.",
    f"{COMMONS}/15_closeup_clean.jpg": "Extreme close-up; characters are too large for a lecture view.",
    f"{COMMONS}/16_lecture_hall_wide.jpg": "A desk occludes the lower part of the board.",
    f"{COMMONS}/17_framed_frontal.jpg": "4:3 framed board; a 16:9 crop cuts the content heavily.",
    f"{ACCESSMATH}/02-12_board_*.png": "Same camera view as t001s with more writing; t001s is the cleanest.",
    "data/stage3/accessmath/clips/clip*_ref_*.png": "Same source as the AccessMath board frames; no separate source file.",
    "data/stage3/lecturemath/groundtruth/*/keyframes/*.png": "The instructor is visible and no source/license file exists.",
}


def verify_asset(asset: BoardAsset) -> dict:
    """Check the image file and its entry in the saved source/license file; return provenance."""
    if not asset.file.is_file():
        raise FileNotFoundError(f"asset image not found: {asset.path} (obtain it from the team Drive)")
    sources = REPO_ROOT / asset.sources_file
    if not sources.is_file():
        raise FileNotFoundError(f"source/license file not found: {asset.sources_file}")
    filename = asset.file.name
    if sources.suffix == ".csv":
        with open(sources, newline="") as handle:
            rows = {row["file"]: row for row in csv.DictReader(handle)}
        if filename not in rows:
            raise ValueError(f"{filename} is not listed in {asset.sources_file}")
        row = rows[filename]
        if row["license"].strip() != asset.license:
            raise ValueError(f"license mismatch for {filename}: {row['license']!r} != {asset.license!r}")
        if row["source_page"].strip() != asset.source_page:
            raise ValueError(f"source page mismatch for {filename}")
        title = row["commons_title"]
    else:
        text = sources.read_text()
        if "No license stated" not in text or "team-internal" not in text:
            raise ValueError(f"{asset.sources_file} does not state the expected usage restriction")
        if asset.source_page not in text:
            raise ValueError(f"source page of {asset.name} is not in {asset.sources_file}")
        title = text.splitlines()[0].strip()
    digest = hashlib.sha256(asset.file.read_bytes()).hexdigest()
    return {**asdict(asset), "crop": list(asset.crop), "source_title": title, "sha256": digest}


def fit_crop(box: tuple[int, int, int, int], aspect: float) -> tuple[int, int, int, int]:
    """Largest centred sub-box of ``box`` with width / height = ``aspect`` (integer pixels)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError("crop box must have a positive size")
    if w / h > aspect:
        nw = max(1, int(round(h * aspect)))
        x0 += (w - nw) // 2
        return x0, y0, x0 + nw, y1
    nh = max(1, int(round(w / aspect)))
    y0 += (h - nh) // 2
    return x0, y0, x1, y0 + nh


def _area_weights(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) matrix: output pixel i averages input pixels by their overlap with its footprint."""
    scale = n_in / n_out
    lo = np.arange(n_out)[:, None] * scale
    hi = lo + scale
    j = np.arange(n_in)[None, :]
    return np.clip(np.minimum(hi, j + 1) - np.maximum(lo, j), 0.0, None) / scale


def area_resize(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Area-average resampling (box filter with fractional overlaps); float32 output."""
    if img.ndim != 3:
        raise ValueError("img must be (H, W, C)")
    wy = _area_weights(img.shape[0], height)
    wx = _area_weights(img.shape[1], width)
    rows = (wy @ img.reshape(img.shape[0], -1).astype(np.float64)).reshape(height, img.shape[1], img.shape[2])
    return np.einsum("ox,hxc->hoc", wx, rows).astype(np.float32)


def load_board(name: str, width: int, height: int) -> tuple[np.ndarray, dict]:
    """Verified, cropped and resized board photo (float32 RGB on the 8-bit grid) and its provenance."""
    if name not in ASSETS:
        raise ValueError(f"unknown board asset {name!r}; choose from {sorted(ASSETS)}")
    asset = ASSETS[name]
    provenance = verify_asset(asset)
    image = io.read_image(asset.file)
    x0, y0, x1, y1 = fit_crop(asset.crop, width / height)
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        raise ValueError(f"crop of {name} is outside the {image.shape[1]}x{image.shape[0]} image")
    board = quantize(area_resize(image[y0:y1, x0:x1], height, width))
    provenance.update(effective_crop=[x0, y0, x1, y1], source_size=[image.shape[1], image.shape[0]],
                      output_size=[width, height])
    return board, provenance
