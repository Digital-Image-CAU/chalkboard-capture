# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,baseline for PyTorch
pytest
```

## Conventions (everyone must follow them)

| Thing | Format |
| --- | --- |
| Image | `np.float32`, values in [0, 1] |
| Color image | RGB, shape `(H, W, 3)` (BGR only exists inside `io.py`) |
| Gray image | shape `(H, W)` |
| Mask | `bool (H, W)`, `True` = instructor (or stroke for board masks) |
| Points | `(x, y)` float arrays |
| Video frames | `(frame_index, frame)` tuples from `io.iter_frames` |

## Rules

- **`cv2` is imported only in `chalkboard_capture/io.py`.** Every processing algorithm is ours (NumPy).
  Tests may use OpenCV as a reference to check our results.
- Algorithms take arrays, never file paths. Reading/writing happens in `io.py` and `__main__.py`.
- No Python loop over pixels: vectorize with NumPy (loop over kernel offsets, shifted slices, cumsum...).
- A primitive is written **once**, in `core/`, by its owner. Need something that does not exist? Ask the owner.
- Unfinished functions `raise NotImplementedError`; their tests are reported as skipped.
- Prototypes go to `experiments/<your-name>/`, then move into the package once they work.

## Owners

| Area | Files | Owner |
| --- | --- | --- |
| Architecture, Stage 1, keyframes, website | `io.py`, `slides/`, `video/keyframes.py`, `video/pipeline.py`, `web/` | Livo (Livoooo) |
| Board / illumination (Stage 2) | `core/color.py`, `core/filters.py`, `core/histogram.py`, `core/geometry.py`, `board/` | Jinyoung (Jin0) |
| Instructor mask, accumulation | `core/morphology.py`, `core/components.py`, `video/mask.py`, `video/accumulate.py`, synthetic data | Jiwon (yjione) |
| Data, evaluation, baseline | `data/`, `eval/`, `baseline/`, OCR | Jeong-won (garden0324) |

## Git workflow

- One branch per feature: `git switch -c board/illumination`
- Open a pull request into `main`, one teammate reviews, then merge. No direct push to `main`.
- Never commit videos or photos (they are in `data/`, ignored by git).
