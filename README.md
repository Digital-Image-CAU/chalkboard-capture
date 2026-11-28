# Chalkboard Note Capture

**Digital Image Processing — Team Project 02 · Chung-Ang University · Fall 2026**

Remove the instructor from lecture recordings and turn board content into clean, readable slides.

> **Status (Nov 10, 2026): architecture in place, Stage 1 working.**
> Stage 1 extracts the 13 slides of a 16-minute real recording (PNG + one PDF) in about 20 s.
> Stages 2 and 3: the structure, I/O, CLI, pipeline glue and function signatures are done;
> their algorithms are documented stubs (`raise NotImplementedError`) waiting for their owners.
> See [Progress](#progress) for the exact list.

---

## Contents

1. [The problem](#the-problem)
2. [The three stages](#the-three-stages)
3. [Quick start](#quick-start)
4. [Architecture](#architecture)
5. [Data flow per stage](#data-flow-per-stage)
6. [Conventions](#conventions)
7. [Design decisions](#design-decisions)
8. [Module reference](#module-reference)
9. [Tests](#tests)
10. [Data](#data)
11. [Team and workflow](#team-and-workflow)
12. [Progress](#progress)
13. [Timeline](#timeline)

---

## The problem

When a lecture is recorded, the instructor always hides part of the board. A one-hour video is also slow to review, and phone photos of a board suffer from perspective distortion, uneven lighting, glare and faint chalk.

This tool takes a recording (or a photo) and produces **one clean image per board state**, with the instructor removed.

Constraints from the course:

- **Classical image processing implemented by the team** (Python + NumPy).
- **OpenCV is used for image/video input and output only.**
- PyTorch is used only for a **neural-network baseline**, which we compare against our classical instructor mask.

---

## The three stages

The system is built in three stages of increasing difficulty. Each stage is usable and demonstrable on its own.

| Stage | Input | Output | Main techniques |
| --- | --- | --- | --- |
| **1 — Annotated slides (MVP)** | Screen recording of slides annotated live | One image per slide, in its final annotated state | Frame differencing, slide-change detection, keyframes |
| **2 — Single board image** | Photo of a board, nobody in front | Clean, high-contrast, rectified board | Illumination normalization, adaptive threshold, morphology, perspective correction |
| **3 — Video with the instructor** | Tripod video, instructor moving in front of the board | Sequence of clean slides without the instructor | Instructor mask, masked background accumulation, keyframes, Stage 2 enhancement |

---

## Quick start

```bash
git clone git@github.com:Digital-Image-CAU/chalkboard-capture.git
cd chalkboard-capture

# Create a virtual environment (either one)
python -m venv .venv && source .venv/bin/activate
# or, if python3-venv is missing on your system:
uv venv && source .venv/bin/activate

pip install -e ".[dev]"            # or: uv pip install -e ".[dev]"
pip install -e ".[dev,baseline]"   # only if you work on the PyTorch baseline

pytest                             # 712 passed, 40 skipped (missing local data / torch), 1 xfailed
```

Command-line usage (each command works as soon as its stage is implemented):

```bash
python -m chalkboard_capture slides data/slides/lecture.mp4     -o outputs/slides  [--step N] [--threshold 0.03] [--min-duration 2]
python -m chalkboard_capture board  data/boards/photo.jpg       -o outputs/board.png [--binarize] [--corners=x1,y1,...,x4,y4 | --select | --no-select]
python -m chalkboard_capture video  data/lectures/l1/video.mp4  -o outputs/video   [--step 5] [--mask offline|rolling|baseline] [--threshold 0.02] [--ocr]
```

`-e` installs the package in *editable* mode: your changes are picked up without reinstalling.

### Optional OCR

Add `--ocr` to any command to also transcribe its output images with a vision model (one `.txt` per image and a `text.md`). OCR is a **supplementary tool**: our contribution is the clean board it reads. The model runs elsewhere and is called through an OpenAI-compatible API, so only these variables change with where it runs:

```bash
export OCR_URL=http://<pc-with-the-model>:11434/v1   # Ollama; or a hosted endpoint
export OCR_MODEL=gemma4                              # the model name on that server
export OCR_API_KEY=...                               # only for a hosted API
python -m chalkboard_capture video data/lectures/l1/video.mp4 -o outputs/video --ocr
```

On the PC running Ollama, start it with `OLLAMA_HOST=0.0.0.0 ollama serve` so other machines can reach it (on a private network such as Tailscale, never open to the internet: Ollama has no password). Without `OCR_URL` / `OCR_MODEL`, or when the server does not answer, the text is skipped and everything else runs as usual.

### Web app

The website runs the three stages for signed-in users: **slides** (video → one image per slide + PDF), **board photo** (corners detected automatically, checked or placed by dragging 4 handles in the browser → straightened and enhanced board) and **lecture video** (instructor removed → one board per full state + PDF). Optional OCR of the results when a model is connected. Accounts need an invitation code; the four **dev** accounts also see the site statistics, every capture and the evaluation results.

```bash
pip install -e ".[dev,web]"
INVITE_CODE=test DEV_ACCOUNTS=livo:password123 uvicorn web.app:app --reload   # http://127.0.0.1:8000
```

```
browser ──upload──► FastAPI (web/app.py) ──► one background worker: web/jobs.py
   ▲                    │                     run_slides | run_board | run_video (+ OCR)
   ├── progress ◄───────┤  GET  /api/jobs/{id}
   ├── corners ─────────┤  POST /api/jobs/{id}/corners      (board photos)
   └── PNG / PDF ◄──────┘  GET  /api/jobs/{id}/files/...
SQLite (web/db.py): accounts (scrypt), sessions (HttpOnly cookie), job history and statistics
```

| File | Role |
| --- | --- |
| `web/app.py` | routes, accounts and sessions, upload limits, job queue (one job at a time), dev API, clean-up |
| `web/jobs.py` | the three runners: inputs → `out/<k>.png`, `slides.pdf`, statistics |
| `web/db.py` | SQLite: users, sessions, jobs (standard library only) |
| `web/static/` | single-page app, no framework: tools, upload progress, corner editor, results, history, dev pages, light/dark |
| `web/reports/` | `results.json` (evaluation numbers on the dev page) and any HTML report pages, shown to devs only |

**Privacy:** uploaded videos and photos are deleted as soon as they are processed; result files are deleted after `RETENTION_HOURS` (the job history and its statistics are kept). Users only see their own captures; devs see all of them.

| Variable | Default | Meaning |
| --- | --- | --- |
| `INVITE_CODE` | empty (sign-up closed) | code asked when creating an account |
| `DEV_ACCOUNTS` | — | `livo:pw,jinyoung:pw,jiwon:pw,jeongwon:pw`; a dev account without one gets a random password written to `$DATA_DIR/dev_accounts.txt` |
| `DATA_DIR` | `outputs/web` (`/data` in Docker) | database and jobs |
| `RETENTION_HOURS` | `48` | result files older than this are deleted |
| `MAX_UPLOAD_MB` / `MAX_PHOTO_MB` | `2000` / `30` | maximum video / photo size |
| `STAGE3_MAX_FRAMES` | `1200` | frames processed at most per lecture video (the step grows with the duration) |
| `REPORTS_DIR` | `web/reports` | where the dev report pages are read |
| `OCR_URL`, `OCR_MODEL`, `OCR_API_KEY` | — | optional OCR, see [Optional OCR](#optional-ocr) |

**Deployment (Coolify).** The root `Dockerfile` builds the image (Python 3.12, `opencv-python-headless`, non-root user, port 8000).
In Coolify: Private Repository (GitHub App) → this repo, branch `main` → build pack *Dockerfile* → port `8000` → domain → persistent storage mounted on `/data` → variables `INVITE_CODE`, `DEV_ACCOUNTS` → Deploy. `GET /health` answers without an account for health checks.

--- | --- | --- |
| `APP_PASSWORD` | empty (no password) | if set, the whole site asks for it (any user name) |
| `DATA_DIR` | `outputs/web` (`/data` in Docker) | where jobs are stored |
| `RETENTION_HOURS` | `6` | results older than this are deleted |
| `MAX_UPLOAD_MB` | `2000` | maximum video size |

**Deployment (Coolify).** The root `Dockerfile` builds the image (Python 3.12, `opencv-python-headless`, non-root user, port 8000).
In Coolify: Private Repository (GitHub App) → this repo → build pack *Dockerfile* → port `8000` → domain → persistent storage mounted on `/data` → `APP_PASSWORD` → Deploy. `GET /health` answers without password for health checks.

---

## Architecture

### Repository layout

```
chalkboard-capture/
├── pyproject.toml           dependencies: numpy, opencv-python | extras: dev (pytest), baseline (torch)
├── README.md                this file
├── CONTRIBUTING.md          conventions, rules, owners, git workflow
├── chalkboard_capture/
│   ├── __main__.py          command-line interface (slides | board | video)
│   ├── io.py                image/video I/O — the ONLY file that imports cv2
│   ├── core/                shared primitives, pure NumPy, written once
│   │   ├── color.py           rgb_to_gray, invert
│   │   ├── filters.py         pad, integral_image, box_mean, convolve2d, gaussian_blur
│   │   ├── histogram.py       histogram, otsu_threshold, stretch
│   │   ├── morphology.py      erode, dilate, opening, closing
│   │   ├── components.py      label, remove_small, keep_largest, fill_holes
│   │   └── geometry.py        order_corners, find_homography, warp_perspective
│   ├── slides/detect.py     Stage 1: slide changes and keyframes
│   ├── board/
│   │   ├── enhance.py         Stage 2: illumination normalization, stroke extraction
│   │   └── rectify.py         Stage 2: board detection, perspective correction
│   ├── video/
│   │   ├── mask.py            Stage 3: classical instructor mask
│   │   ├── accumulate.py      Stage 3: masked background accumulation
│   │   ├── keyframes.py       Stage 3: board-state changes
│   │   └── pipeline.py        Stage 3: glue (mask → accumulate → keyframes → enhance)
│   ├── eval/metrics.py      PSNR, SSIM, recovered area, slide-change precision/recall
│   └── baseline/segment.py  PyTorch person segmentation (same interface as the classical mask)
├── tests/                   pytest; OpenCV allowed here as a reference implementation
├── experiments/             free zone for personal prototypes (never imported by the package)
├── web/                     website: FastAPI app (app.py) + one HTML page (static/index.html)
├── Dockerfile               image of the website, deployed with Coolify
└── data/                    NOT in git — videos and photos live on the shared Drive
```

### Dependency graph

Dependencies always point **downwards**. `core/` knows nothing about the stages, and the stages do not know each other, except Stage 3 which reuses the Stage 2 enhancement (as planned).

```mermaid
flowchart TD
    CLI["__main__.py<br/>command-line interface"]
    IO["io.py<br/>the only cv2 import"]
    S1["slides/<br/>Stage 1"]
    S2["board/<br/>Stage 2"]
    PIPE["video/pipeline.py<br/>Stage 3 glue"]
    MASK["video/mask.py<br/>classical mask"]
    BASE["baseline/segment.py<br/>PyTorch mask"]
    ACC["video/accumulate.py"]
    KEY["video/keyframes.py"]
    EVAL["eval/metrics.py"]
    CORE["core/<br/>color · filters · histogram · morphology · components · geometry"]

    CLI --> IO
    CLI --> S1
    CLI --> S2
    CLI --> PIPE
    CLI -. "--baseline" .-> BASE
    PIPE --> MASK
    PIPE --> ACC
    PIPE --> KEY
    PIPE --> S2
    S1 --> CORE
    S2 --> CORE
    MASK --> CORE
    ACC --> CORE
    KEY --> CORE
    EVAL --> CORE
```

Reading and writing files happens only at the two ends (`io.py` and `__main__.py`). Everything in between takes and returns NumPy arrays.

---

## Data flow per stage

### Stage 1 — Annotated slides

```mermaid
flowchart LR
    V["video"] --> F["io.iter_frames<br/>one frame every 0.5 s"]
    F --> G["downscale x4 + gray"]
    G --> D["changed_ratio<br/>vs previous sample"]
    D --> C{"> 3 %?"}
    C -- "no: annotation<br/>or cursor" --> E["extend current segment"]
    C -- "yes" --> N["start new segment"]
    E --> CL["clean-up"]
    N --> CL
    CL --> O["one Slide per segment<br/>(its last frame)<br/>→ PNG + slides.pdf"]
```

**Change score.** `changed_ratio` = fraction of pixels whose gray level changed by more than 0.1 since the previous sample. It is more robust than the mean difference: a few dark pen strokes barely move it, a new slide moves it a lot. Comparing with the *previous sample* (not with the start of the slide) means annotations that accumulate over minutes never add up to a false change.

**Measured on the first real recording** (16 min of annotated slides, `experiments/stage1/diff_signal.py`):

| Event | Changed pixels between two samples 0.5 s apart |
| --- | --- |
| Pen strokes, cursor, compression noise | ≤ 0.2 % |
| Slide change (even between two slides with the same header) | 11 % – 100 % |

The 3 % threshold sits in a very wide gap, so the result is not sensitive to its exact value.

**Clean-up.** Real recordings contain traps that a threshold alone turns into fake slides. The segments are cleaned in order:

| Trap (seen in the recording) | Handling |
| --- | --- |
| Black transition frames before the last slide | Blank segments (very low standard deviation) are dropped. |
| A single corrupted frame (codec glitch) in the middle of a slide | The segment after it shows the same slide as before: it is merged back into that slide, even if short, so the last annotations are kept. |
| Short segments showing something new (glitch, slides skipped quickly) | Dropped if shorter than `--min-duration` (2 s). |

**Output.** For each slide, its last sampled frame (all annotations done), written as `slide_<k>_f<frame>.png` and gathered in `slides.pdf` (`io.write_pdf`: JPEG pages in a minimal hand-written PDF, no extra dependency). The CLI derives the sampling step (0.5 s) and the minimum duration from the video fps.

**Result:** 13/13 slides, the glitch and the black frames removed, ~20 s of processing for 16 min of video. The ground truth (`data/slides/test_image_processing.txt`, 12 slide changes) still has to be checked by hand: it was drafted from the same signal, so the current precision/recall of 1.0 against it proves nothing yet.

`annotation_mask` (difference with the first, clean frame of a slide) is available but not used yet.

### Stage 2 — Single board image

```mermaid
flowchart LR
    I["board photo RGB"] --> G["rgb_to_gray"]
    G --> Q{"chalkboard?"}
    Q -- "yes" --> INV["invert<br/>(bright chalk → dark ink)"]
    Q -- "no" --> L
    INV --> L["estimate_background<br/>closing + Gaussian blur"]
    L --> N["normalize_illumination<br/>gray / background"]
    N --> S["stretch<br/>contrast"]
    S --> B{"binarize?"}
    B -- "no" --> OUT["clean gray board"]
    B -- "yes" --> T["adaptive_threshold<br/>local mean − c"] --> R["remove_small"] --> OUT
```

The image is modeled as **image = illumination × board**. Illumination varies slowly (shadows, glare), strokes are thin. A morphological closing larger than the stroke width erases the strokes and leaves the illumination; dividing by it flattens the background to ≈ 1. Board detection and perspective correction (`board/rectify.py`) come after enhancement works.

### Stage 3 — Video with the instructor

```mermaid
flowchart LR
    F["io.iter_frames"] --> M["mask_fn(frame)<br/>InstructorMasker or PersonSegmenter"]
    F --> A
    M -- "bool mask<br/>True = instructor" --> A["BoardAccumulator.update<br/>copy pixels where mask is False"]
    A -- "board, known" --> K["select_keyframes<br/>new writing / erasing"]
    K --> E["enhance_board<br/>(Stage 2)"]
    E --> O["slide_000_f456.png ..."]
```

**Classical instructor mask** (`video/mask.py`):

```
frames ──► temporal median over N sampled frames ──► background B
frame t ─┬─► |frame − B| > T ─────────┐
         └─► |frame − prev| > T ──────┴─► union ─► opening ─► closing ─► remove small components ─► fill holes ─► safety dilation ─► mask
```

| Step | Why |
| --- | --- |
| Temporal median | The instructor covers a given pixel less than half of the time, so the median is the board, even if the instructor stands still for a while. |
| Frame difference | Catches fast movement the median has not absorbed yet. |
| Opening (small) | Removes noise and **thin chalk strokes**: new writing also differs from the background, but it is thin. |
| Closing (large) | Fills holes inside the body (clothes the same color as the board). |
| Remove small components | The instructor is one big blob; everything else is noise. |
| Safety dilation | **Too big is better than too small**: an over-masked pixel is recovered later, an under-masked one leaves a "ghost" of the instructor in the reconstruction. |

**Keyframes** (`video/keyframes.py`): a board fills up while the instructor writes, then is erased. The useful pictures are the board **just before each erasure** (when it holds the most content) and the board at the end.

| Step | Why |
| --- | --- |
| Ink map | On a ~320 px wide copy, a pixel is ink when it differs from its neighborhood mean: chalk or marker, the polarity does not matter. Never-seen pixels (`known` False) are ignored, so the board appearing as the instructor moves is not a change. |
| Keep the fullest state | A copy of the most complete board since the last keyframe (the accumulator updates its board in place). |
| Erasure | When ≥ 20 % of that state's ink is gone, it becomes a keyframe. Erasing is gradual, so the loss is measured against the fullest state, not the previous frame. |
| Partial erasure | When ≥ 10 % is gone for 5 s (a quarter of `--min-age`), an erasure has started: the kept state stays the board from before it, even if new writing over the erased part brings the loss back down. If no full erasure follows, that board and the final board are both output. |
| Old writing only (`--min-age 20`) | Only ink that stayed ≥ 20 s counts as erased. When the mask misses an instructor standing still, they are copied onto the board ("ghost"); the ghost leaving must not look like an erasure. |
| End of video | The last board is the last keyframe; if the video ends during a partial erasure, the board before it is output too. A keyframe within `--threshold` of the previous one is not repeated. |

| Video | Keyframes | Notes |
| --- | --- | --- |
| Synthetic `lecture` (true masks) | 2 / 2 | full board and board after erasure, within 0.06 % of the true boards |
| LectureMath `chalk_short_spring` (144 s, 720p) | 2 / 2 | at 131.8 s and 144 s, ground truth 130.4 s and 140.4 s; no instructor in front, a small arm ghost on the first |
| AccessMath `clipA`, `clipB` (whiteboard, writing only) | 1 each | the full board, clean |
| AccessMath `lecture_01_part_3` (9.5 min, whiteboard) | 2 | at 4:40, just before a partial erasure, and the final board at 9:25 (same with `--step 5` and `--step 15`). The first already shows the eraser's first stroke (blank patch bottom left): it is under 5 % of the board, not yet distinguishable from noise. |

Mask preset (`--preset`, and an option on the website): **P1 is the default.** On the final keyframes, P1 and P3 give the same boards on `clipA` and `clipB`; on `chalk_short_spring` P3 leaves a large ghost and loses one keyframe, on the 12 min `chalk_long_matrix_inverse` P3 is cleaner (P1 leaves a small ghost). P3 keeps every processed frame in memory (1.4 GB vs 0.7 GB on the long lecture). LectureMath's 6 ground-truth keyframes for that lecture are snapshots of a board that only fills up (no erasure); we output the complete final board, which contains all of them.

Speed: about 2 min for the 144 s 720p video and 1 min 40 for 80 s of 1080p on a PC (every 5th frame), under 1 GB of memory. The offline mask reads ~20 frames around each frame: `io.GridReader` decodes the video once, in order, and keeps a sliding window of reduced frames (13–21× faster than seeking for every read, same masks).

**Scenes:** the video is split at camera cuts (more than 60 % of the picture changes at once) and the accumulator is `reset()` for each scene, so two views are never mixed. Tripod recordings are one scene.

**Accumulation:** `BoardAccumulator` keeps the reconstructed `board` and a `known` mask (pixels seen at least once without the instructor). When the instructor moves, hidden content is revealed and copied in. `known` gives the *recovered area* metric and lets us mark never-seen regions instead of guessing them.

If the instructor leaves the board at some point, the whole board is recovered at once: one pipeline covers both situations.

---

## Conventions

| Thing | Format |
| --- | --- |
| Image | `np.float32`, values in **[0, 1]** |
| Color image | **RGB**, shape `(H, W, 3)` — BGR exists only inside `io.py` |
| Gray image | shape `(H, W)` |
| Mask | `bool (H, W)`, `True` = instructor (or stroke, for board masks) |
| Board output (Stage 2) | always **dark strokes on a white background** |
| Points | `(x, y)` float arrays |
| Video frames | `(frame_index, frame)` tuples, from `io.iter_frames` |
| Filter borders | `reflect` padding (same as OpenCV `BORDER_REFLECT_101`) |
| Morphology | square structuring element of odd `size`, edge-replicated borders |

Rules:

- `cv2` is imported **only** in `chalkboard_capture/io.py`. Check with `grep -r "import cv2" chalkboard_capture/`.
- Algorithms take **arrays**, never file paths.
- **No Python loop over pixels.** Vectorize: loop over kernel offsets and add shifted slices, use `cumsum` for integral images. (Exception: connected-component labeling, run on a downscaled mask.)
- A primitive is written **once**, in `core/`, by its owner.

---

## Design decisions

**Installable package (`pyproject.toml`, `pip install -e .`).**
`import chalkboard_capture` works from tests, experiments and the CLI without `sys.path` hacks, and one command installs the same dependencies for everyone. PyTorch is an optional extra so that nobody needs a 2 GB download to work on filters.

**A single I/O module.**
The course allows OpenCV only for I/O, and isolating it makes that rule trivial to check. It also removes the two most common bugs in one place: BGR/RGB confusion, and `uint8` overflow (`10 − 20 = 246` in `uint8`, which silently breaks any frame difference or division by a background). With float images in [0, 1], thresholds mean the same thing in every module (`0.1` = 10 % of the range).

**Frames are streamed, never loaded all at once.**
One minute of 1080p at 30 fps is 1 800 frames of ~25 MB each in float32, about 45 GB. `iter_frames` is a generator, and skipped frames (`step`) are grabbed without being decoded. The Stage 3 pipeline is a chain of generators, so memory stays constant whatever the video length.

**Algorithms take arrays, not paths.**
They can be tested with synthetic arrays and reused: Stage 3 calls the Stage 2 `enhance_board` on an in-memory board.

**`core/` separated from the stages, one owner per file.**
The primitives are shared by several stages; without a single owner we would end up with four convolutions and four sets of bugs. One owner per file also means two people almost never edit the same file, so almost no git conflicts.

**Stubs instead of empty files.**
Each signature and docstring is a contract: input, output, format and expected algorithm. Code can call a function before it exists, and when it is implemented everything plugs in. Unfinished functions `raise NotImplementedError` (a loud failure, not a silent `None`), and their tests are reported as *skipped*: the suite stays green and the skipped count is a progress indicator.

**Compositions already implemented.**
`opening`, `closing`, `remove_small`, `keep_largest` and `fill_holes` only combine `erode`, `dilate` and `label`. They are written already, so the real to-do list is reduced to the base primitives.

**The mask is a callable object.**
The classical mask needs memory (frames for the median, previous frame), hence a class, but the pipeline only sees a function `frame → bool mask`. `PersonSegmenter` (the PyTorch baseline) has **exactly the same interface**, so the baseline comparison is fair: same pipeline, same accumulation, same metrics, only the mask changes (`--baseline`).

**Accumulator updated in place.**
It avoids copying ~25 MB per frame. Consequence: whoever keeps a board (e.g. `select_keyframes`) must store a copy.

**One CLI sub-command per stage, with lazy imports.**
Each stage is demonstrable alone, as in the incremental plan. Imports happen inside each command, so a broken stage does not break the others and torch is only loaded with `--baseline`.

**Not included on purpose:** CI, YAML configuration, GUI, class hierarchies. For a four-week project, plain NumPy functions with default parameters are enough.

---

## Module reference

| Module | To implement | Already implemented | Owner |
| --- | --- | --- | --- |
| `io.py` | — | `read_image`, `write_image`, `video_info`, `iter_frames`, `write_video`, `write_pdf`, `show` | Architecture |
| `__main__.py` | — | `slides`, `board`, `video` sub-commands | Architecture |
| `core/color.py` | — | `rgb_to_gray`, `invert` | Board / illumination |
| `core/filters.py` | `integral_image`, `box_mean`, `gaussian_kernel1d`, `convolve2d`, `separable_filter`, `gaussian_blur` | `pad` | Board / illumination |
| `core/histogram.py` | `histogram`, `otsu_threshold`, `stretch` | — | Board / illumination |
| `core/geometry.py` | `order_corners`, `find_homography`, `warp_perspective` | — | Board / illumination |
| `core/morphology.py` | `erode`, `dilate` | `opening`, `closing` | Instructor mask |
| `core/components.py` | `label` | `areas`, `remove_small`, `keep_largest`, `fill_holes` | Instructor mask |
| `slides/detect.py` | — | `extract_slides`, `changed_ratio`, `frame_difference`, `annotation_mask`, `slide_changes` | Architecture / Stage 1 |
| `board/enhance.py` | `is_chalkboard`, `estimate_background`, `normalize_illumination`, `adaptive_threshold`, `enhance_board` | — | Board / illumination |
| `board/rectify.py` | `detect_board`, `rectify` | — | Board / illumination |
| `video/mask.py` | `median_background`, `difference_mask`, `clean_mask`, `InstructorMasker.__call__` | `InstructorMasker.__init__` | Instructor mask |
| `video/accumulate.py` | `BoardAccumulator.update` | `recovered_ratio` | Architecture / Stage 1 |
| `video/keyframes.py` | `content_change`, `select_keyframes` | — | Architecture / Stage 1 |
| `video/pipeline.py` | — | `board_states`, `process_video` | Architecture |
| `eval/metrics.py` | `ssim` | `psnr`, `recovered_area`, `slide_change_pr` | Data / evaluation |
| `baseline/segment.py` | `PersonSegmenter.__call__` | `PersonSegmenter.__init__` | Data / evaluation |

---

## Tests

```bash
pytest          # all tests
pytest -rs      # also show why tests are skipped
```

- A test that calls a function not written yet is reported as **skipped** (see `tests/conftest.py`), not failed.
- **OpenCV is allowed in tests** as a reference implementation (e.g. our `gaussian_blur` vs `cv2.GaussianBlur`). Image borders are excluded from comparisons, since border handling may differ.

| File | Test | What it protects |
| --- | --- | --- |
| `test_io.py` | `test_image_roundtrip` | Write then read an image: same shape, `float32`, values within 1/255 (scaling and rounding). |
| | `test_rgb_order` | A pure red image reads back as `[1, 0, 0]`. A BGR/RGB swap at both write and read would cancel out in the round-trip test; this one catches it. |
| | `test_video_roundtrip` | `video_info` returns width and height in the right order, and `iter_frames(step=3)` yields exactly frames 0, 3, 6, 9 (frame indices date the slide changes). |
| `test_core.py` | `test_rgb_to_gray` | BT.601 weights. |
| | `test_box_mean`, `test_gaussian_blur` | Our filters vs OpenCV. |
| | `test_erode_dilate` | Our min/max filters vs OpenCV. |
| | `test_label` | 2 components in 8-connectivity, 3 in 4-connectivity on a diagonal case. |
| | `test_otsu_bimodal` | Otsu threshold falls between the two modes. |

Current result: **712 passed, 40 skipped, 1 xfailed.** (`test_web.py` uploads a synthetic video to the API and checks the PDF and the password; it is skipped without the `web` extra.) (`test_slides.py` runs Stage 1 on a synthetic recording with a corrupted frame and a black transition.) Add a test for every primitive you write.

---

## Data

Videos and photos are **not** stored in git; they are shared on the team Drive (link in [`data/README.md`](data/README.md)). Expected layout:

```
data/
  slides/<name>.mp4             Stage 1: screen recording of annotated slides (e.g. OBS)
  slides/<name>.txt             ground truth: one slide-change frame index per line
  boards/<name>.jpg             Stage 2: board photos, nobody in front, various angles and lighting
  lectures/<name>/video.mp4     Stage 3: tripod video with the instructor
  lectures/<name>/reference.jpg same framing, nobody in front → needed for PSNR / SSIM
```

Recording rules:

- **Tripod**, no zoom during the recording.
- **Lock exposure and focus** on the phone (long press on the screen). Otherwise brightness changes when the instructor enters the frame and the whole image shows up in the frame difference.
- Always take the **reference photo** with exactly the same framing: without it, Stage 3 cannot be evaluated.
- Ask the instructor for permission before recording any lecture.

---

## Team and workflow

| Role | Now | Files |
| --- | --- | --- |
| **Architecture → Stage 1 → accumulation & keyframes** | Repository structure (done), Stage 1 (done), next: accumulation and keyframes | `io.py`, `__main__.py`, `slides/`, `video/accumulate.py`, `video/keyframes.py`, `video/pipeline.py` |
| **Data → evaluation & baseline** | Collect slide recordings, board photos, lecture videos + references | `data/`, `eval/`, `baseline/` |
| **Board / illumination (Stage 2)** | Illumination normalization + adaptive threshold | `core/color.py`, `core/filters.py`, `core/histogram.py`, `core/geometry.py`, `board/` |
| **Instructor mask** | Background model, frame difference, mask cleaning | `core/morphology.py`, `core/components.py`, `video/mask.py` |

Names are filled in [`CONTRIBUTING.md`](CONTRIBUTING.md). All members take part in data collection, testing, the report and the presentation.

Git workflow:

1. One branch per feature: `git switch -c board/illumination`
2. Prototype freely in `experiments/<your-name>/` if needed, then move the code into the package.
3. Run `pytest`, open a pull request into `main`, one teammate reviews, merge.
4. No direct push to `main`. Never commit data.

---

## Progress

**Done**

- [x] Repository, package structure, conventions, `CONTRIBUTING.md`
- [x] `io.py`: image/video read and write, streamed frames, PDF export, click window for board corners
- [x] `core/` primitives: filters, color, histogram, geometry (homography, warp) · morphology, components
- [x] Stage 1: `extract_slides`, 12/12 slide changes on the hand-checked recording (precision 1.0, recall 1.0)
- [x] Stage 2: illumination normalization, contrast, binarization; automatic board detection and rectification (`--corners` / click window when detection fails)
- [x] Stage 3: instructor mask (rolling and offline P1/P3), board accumulation, keyframes, scene cuts
- [x] Synthetic lecture videos with ground-truth masks (8 scenarios, V2 with photographic boards)
- [x] Neural baseline (DeepLabV3) and evaluation script (`python -m chalkboard_capture.eval.evaluate slides|masks|video`)
- [x] Website: accounts (invitation code, 4 dev accounts), the three stages, corner editor, OCR option, dev statistics; Dockerfile for Coolify

**Next**

- [ ] Stage 3 on real lecture videos: keyframes and processing time
- [ ] Rebuilt board quality (PSNR, SSIM, recovered area) on videos with a reference image
- [x] Optional OCR client (`--ocr`, OpenAI-compatible endpoint: Ollama or hosted)
- [ ] OCR measurement: character error rate on the original frame vs our rebuilt board

---

## Timeline

| Period | Tasks |
| --- | --- |
| Week 10 (Nov 2 – 5) | Survey & plan, proposal presentation (Nov 5), repository setup |
| Week 11 (Nov 6 – 12) | Architecture, data collection, **Stage 1**, start of illumination and mask prototypes |
| Week 12 (Nov 13 – 19) | **Stage 2** (enhancement, board detection), instructor mask |
| Week 13 (Nov 20 – 28) | **Stage 3** (accumulation, keyframes), baseline comparison, evaluation · **source code submission Nov 28** |
| Week 14 (Nov 29 – Dec 1) | Final report, slides, demonstration video (Dec 1) |
| Weeks 14 – 15 (Dec 3 / Dec 10) | Final presentation and demonstration |
