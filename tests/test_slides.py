"""Stage 1 on a synthetic recording: 3 slides, annotations, a corrupted frame and a black transition."""

import numpy as np

from chalkboard_capture.eval.metrics import slide_change_pr
from chalkboard_capture.slides.detect import annotation_mask, changed_ratio, extract_slides, slide_changes

H, W = 72, 128


def make_slide(seed: int) -> np.ndarray:
    img = np.ones((H, W, 3), np.float32)
    rng = np.random.default_rng(seed)
    for _ in range(6):  # "text lines"
        y, x = rng.integers(5, H - 10), rng.integers(5, W // 2)
        img[y : y + 3, x : x + rng.integers(20, W // 2)] = 0.2
    return img


def recording():
    """(index, frame) every 12 frames; slide changes at frames 240 and 480.
    Annotations are drawn on row 68, below the text area (rows 5-64)."""
    slides = [make_slide(1), make_slide(2), make_slide(3)]
    frames = []
    for idx in range(0, 720, 12):
        k = idx // 240
        f = slides[k].copy()
        n_strokes = (idx % 240) // 24  # annotations accumulate
        for j in range(n_strokes):
            f[68, 10 + 4 * j : 13 + 4 * j] = [1.0, 0.0, 0.0]
        if idx == 120:
            f = np.random.default_rng(0).random((H, W, 3), dtype=np.float32)  # corrupted frame
        if idx in (456, 468):
            f = np.zeros_like(f)  # black transition before slide 3
        frames.append((idx, f))
    return frames


def test_changed_ratio():
    a = np.zeros((10, 10), np.float32)
    b = a.copy()
    b[:5] = 1.0
    assert changed_ratio(a, b) == 0.5


def test_extract_slides_synthetic():
    slides = extract_slides(recording(), min_frames=48, scale=1)
    assert len(slides) == 3
    assert slide_changes(slides) == [240, 480]
    # first slide keeps its last annotated frame, despite the corrupted frame in the middle
    assert slides[0].end == 228
    assert np.allclose(slides[0].image[68, 10], [1.0, 0.0, 0.0])


def test_annotation_mask():
    clean = make_slide(1)
    annotated = clean.copy()
    annotated[68, 10:20] = [1.0, 0.0, 0.0]
    mask = annotation_mask(clean, annotated)
    assert mask[68, 10:20].all() and mask.sum() == 10


def test_slide_change_pr():
    assert slide_change_pr([100, 205, 400], [100, 200, 300], tolerance=10) == (2 / 3, 2 / 3)
    assert slide_change_pr([], []) == (1.0, 1.0)
    assert slide_change_pr([100, 101], [100], tolerance=5) == (0.5, 1.0)  # one-to-one matching
