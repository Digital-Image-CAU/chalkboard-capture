# Synthetic lecture data with ground-truth instructor masks

Reproducible test data for Stage 3: a clean board, a synthetic instructor with a
pixel-exact binary mask, and lecture frames composited from them. Everything is NumPy
(OpenCV is used only through `chalkboard_capture/io.py` for PNG/MP4 I/O). Generated files
go to `outputs/` (ignored by git); no videos or images are committed.

## Files

| File | Purpose |
|---|---|
| `synthetic_board.py` | Handwritten-style stroke font, equation/plot/triangle/circle layout, board renderer |
| `synthetic_instructor.py` | Instructor figure (walking legs, two-bone arms, chalk/eraser), SDF rasterizer, exact mask |
| `synthetic_lecture.py` | Config, scenario timelines, frame compositing, saving, `SyntheticSequence` reader |
| `generate_synthetic_lecture.py` | Command-line generator; also writes `preview.png` and `report.html` |
| `tests/test_synthetic_lecture.py` | Unit tests (mask correctness, shapes, dtypes, ranges, reproducibility) |

## Usage

Run from the repository root.

```bash
# All eight scenarios, 120 frames each at 640x360, seed 0
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture.py --scenario all

# One scenario with a custom size, frame count, seed and a (lossy) preview video
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture.py --scenario lecture \
    --frames 240 --width 1280 --height 720 --seed 3 --video

# Open the overview of a scenario
open outputs/stage3/synthetic/lecture/report.html
```

Options: `--board-style {chalkboard,whiteboard}`, `--noise-sigma` (default 0.003, 0 = noise
free), `--edge-width` (silhouette anti-aliasing in pixels, 0 = hard edges), `--fps`,
`--output`, `--force`. A non-empty scenario directory is refused unless `--force` is given;
files are then overwritten but never deleted.

## Scenarios

| Scenario | What happens | Main use |
|---|---|---|
| `moving` | Instructor walks back and forth in front of a fully written board | Median background, frame differencing |
| `stationary` | Walks in, then stands perfectly still pointing at the board | Stationary-instructor absorption |
| `writing` | Writes two equations and a plot; the board grows | Board change while occluded |
| `erasing` | Sweeps an eraser over the equations; the board shrinks | Erase detection |
| `leaving` | Stands, walks out of the frame; the clean board stays visible | Instructor leaving, full recovery |
| `low_contrast` | Walking instructor with clothes close to the board colour (`contrast` 0.12) | Detector sensitivity |
| `illumination` | Walking instructor, gain drift, rotating shading gradient, abrupt exposure step | Illumination robustness |
| `lecture` | Enter, write, point, erase, stand, leave, absent in one clip | End-to-end reconstruction |

For one seed every scenario uses the same board, so results are comparable across scenarios.

## Output layout

```
outputs/stage3/synthetic/<scenario>/
  frames/frame_0000.png        lecture frames (float32 RGB on the 8-bit grid)
  masks/mask_0000.png          instructor masks, 255 = instructor
  board_states/state_000.png   clean board ground truth for each board state
  board_initial.png, board_final.png
  metadata.json                config, conventions, groups, board states/segments, per-frame metadata
  frames.csv                   per-frame metadata as a table
  preview.png, report.html     contact sheet and overview (English labels)
  lecture.mp4                  only with --video (lossy; the PNGs are the ground truth)
```

## Definitions

- Images are float32 RGB in [0, 1]; masks are bool `(H, W)` with `True` = instructor.
- `mask = alpha > 0`: every pixel the silhouette touches, including the one-pixel
  anti-aliased border. With `edge_width = 0` the mask is the hard silhouette.
- `frame = quantize((board * (1 - alpha) + instructor) * L + noise)`, where `board` is the
  clean board of the frame's `board_state` at nominal illumination and
  `L = illumination_field(...)` is rebuilt from `illumination_gain`, `illumination_gradient`
  and `illumination_angle` in the metadata. Pixels outside the mask equal
  `quantize(board * L + noise)`.
- Board states are sets of visible strokes. They change only through writing or erasing.
  `board_segments` lists the contiguous frame ranges of each state with an
  `observable_ratio`: the fraction of pixels that are unoccluded in at least one frame of
  the segment, i.e. the best any reconstruction of that state can achieve.
- Seeds: the board uses `[seed, 0]`, the scenario timeline `[seed, 1, scenario_index]`, and
  the sensor noise of frame `i` uses `[seed, 2, i]`. The same configuration always gives
  byte-identical PNG files.

## Using the data for BoardAccumulator evaluation

```python
import sys
sys.path.insert(0, "experiments/jiwon")
from synthetic_lecture import load_sequence

seq = load_sequence("outputs/stage3/synthetic/lecture")
for index, frame in seq.iter_frames(step=5):   # (frame_index, float32 RGB), like io.iter_frames
    mask = seq.mask(index)                      # ground-truth bool mask
    truth = seq.board(index)                    # clean board for this frame
final_truth = seq.board(seq.frame_count - 1)
reachable = seq.observable_mask()               # pixels a perfect reconstruction can recover
```

`seq.frame_reader` has the `(index, frame)` signature expected by `OfflineInstructorMasker`.
Compare an accumulator's `board`/`known` with `board(i)` and `observable_mask()` using
`eval.psnr` and `eval.recovered_area`. To test the accumulator alone, feed it the ground-truth
masks; to test the whole pipeline, feed it masks from `InstructorMasker` or
`OfflineInstructorMasker` and compare against the same ground truth.

## Limitations

- The silhouette is a simplified articulated figure (frontal view, flat shading), not a
  photorealistic person; the board has no shadows cast by the instructor.
- Erasing removes whole strokes and leaves no chalk dust; writing reveals whole strokes.
- Illumination is a global gain plus one linear gradient, applied to the whole scene
  including the instructor. There is no colour cast, glare or camera motion.
- The instructor never crosses the board plane and always uses the right hand for tools.
- The writing/erasing areas are limited to the upper 55% of the board so that the arm can
  reach them; the lower part holds static content.
- `lecture.mp4` is lossy (mp4v). Evaluate on the PNG files.

## Evaluating `OfflineInstructorMasker` on the synthetic data

```bash
.venv/bin/python -B experiments/jiwon/evaluate_synthetic_masks.py            # P1 and P2, grids step5 and step1
open outputs/stage3/synthetic_eval/report.html
```

`evaluate_synthetic_masks.py` runs the unmodified production masker with `mask_frame(index, frame)`
on every evaluated frame and compares the result with the ground-truth masks. `synthetic_mask_metrics.py`
holds the metric rules, aggregation and error classes (unit-tested in
`tests/test_synthetic_mask_evaluation.py`). Outputs go to `outputs/stage3/synthetic_eval/`:
`frame_metrics.csv`, `scenario_summary.csv`, `phase_summary.csv`, `summary.json`, `report.html`,
`predictions/*.npz` (bit-packed masks) and `images/` (GT | prediction | overlay triplets and a P1/P2
failure comparison). Grid `step5` evaluates every 5th frame (default masker grid); `step1` evaluates
every frame. Empty-GT frames: IoU/F1 = 1 if the prediction is also empty, precision is undefined for an
empty prediction, recall and FNR are undefined for an empty GT; pooled, frame-mean and scenario-mean
aggregates are reported separately. Use `--force` to overwrite an existing output folder.

## V2 (P0): real board photographs and long timelines

V2 keeps the V1 instructor, compositor, writer and reader, and adds real board photographs and
30-second scenarios. V1 scenarios, files and evaluation results are unchanged (`save_sequence` now
delegates to `save_plan`; regenerated V1 files are byte-identical to the previous ones).

| File | Purpose |
|---|---|
| `synthetic_assets.py` | Board-photo manifest, source/license verification against the saved `SOURCES` files, crop, NumPy area resize |
| `synthetic_lecture_v2.py` | `SyntheticConfigV2`, `PhotoBoard`, `moving_long` / `stationary_long` timelines, `save_sequence_v2`, `verify_saved_sequence` |
| `generate_synthetic_lecture_v2.py` | `assets` (contact sheet) and `generate` sub-commands |
| `tests/test_synthetic_lecture_v2.py` | V2 tests (data-free core tests; real-asset tests skip without the team data) |

```bash
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py assets
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py generate --scenario all \
    --width 320 --height 180 --fps 10 --frames 300 --output outputs/stage3/synthetic_v2/preview --verify
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py generate --scenario stationary_long \
    --output outputs/stage3/synthetic_v2/full --verify
.venv/bin/python -B experiments/jiwon/evaluate_synthetic_masks.py --data outputs/stage3/synthetic_v2/full \
    --scenarios stationary_long --output outputs/stage3/synthetic_v2/eval_full
```

Board assets (all already in `data/`; nothing is downloaded). Each one is checked against its
`SOURCES.csv` / `SOURCES.txt` entry before use, and its SHA-256 is stored in `metadata.json`.

| Asset | Source file | License | Notes |
|---|---|---|---|
| `chalk_black_sparse` (default) | `data/stage2/commons/09_far_small_board_b.jpg` | CC BY-SA 4.0 | Frontal, little writing |
| `chalk_gray_dense` | `data/stage2/commons/01_faint_chalk_frontal_a.jpg` | CC BY 4.0 | Frontal, dense faint writing |
| `chalk_green_wide` | `data/stage2/commons/13_green_wide_faint.jpg` | CC BY 2.5 | Two-panel green board |
| `chalk_brown_cc0` | `data/stage2/commons/12_old_board_frontal.jpg` | CC0 | Worn board, large writing |
| `whiteboard_accessmath` | `data/stage2/whiteboard_accessmath/01_board_t001s.png` | none stated | Team-internal testing only; do not redistribute |

Credit the authors (see `SOURCES.csv`) when sharing images derived from CC BY / CC BY-SA assets;
CC BY-SA derivatives keep the same license.

Scenarios (default 640x360, 30 fps, 900 frames = 30 s; all lengths are fractions of the clip):

| Scenario | Timeline |
|---|---|
| `moving_long` | Minimum-jerk walks between random waypoints (mean 0.07-0.14 frame widths/s) with 0.4-1.5 s pauses, half of them pointing |
| `stationary_long` | Enter 13%, raise hand 3%, perfectly still 50% (15 s of 30 s), lower hand 3%, move 10%, stand 5%, leave 10%, absent 6% |

Ground truth and conventions are the V1 ones. The photo (writing included) is the single clean-board
state of every frame; no erased background is estimated. `metadata.json` has `schema_version: 2` and
the extra keys `generator`, `background` (provenance), `timeline` (phases) and
`longest_still_interval`. `verify_saved_sequence` (`generate --verify`) re-renders the scenario from its
metadata and checks every stored frame, mask and board bit for bit; it writes `validation.json`.

V2 P0 limitations: the instructor is still the procedural V1 figure (no photographic sprite), there is
no writing or erasing on photo boards, no shadows, illumination change or compression, the instructor
scale is not calibrated to the writing size of each photo, and the pointing pose raises the hand
rather than touching the board.

## V2 P1: instructor sprites

`synthetic_sprites.py` adds photographic-sprite support while the procedural figure stays the default
(`sprite=""`; P0 files are byte-identical). A sprite directory holds `rgb.png` (straight colour),
`alpha.png` (8-bit grey matte) and `SOURCE.json` (title, author, license, url, redistributable,
`alpha_provenance`, `alpha_reviewed`, `photographic`, `person_height_m`, `facing`). RGB and alpha are
separate files because `io.read_image` drops PNG alpha channels.

Ground truth: the sprite is cropped to its silhouette, resized once per sequence (area resampling of
premultiplied RGB and of alpha; alpha rounded to the 8-bit grid; premultiplied colour clamped to the
alpha and zeroed where the alpha is zero), optionally mirrored, and placed at integer offsets. The
compositor blends with that alpha and the mask is `alpha > 0` of the same array, so frames are never
resampled and every pixel outside the mask is the untouched board.

Alpha provenance policy: `model_prediction` mattes are rejected unless `alpha_reviewed` is true; masks
predicted by this project's InstructorMasker must never be used. Mattes with detached fragments
(largest component < 99%) or a person touching the image border are rejected.

Scale: sprite height = `person_height_m / frame_height_m * frame_height * sprite_scale`, feet placed
`frame_bottom_above_floor_m` below the frame (`BOARD_SCALE` in `synthetic_lecture_v2.py`). These per-board
values are estimates from writing size and typical board heights, not measurements. With a sprite, poses are
rigid: walks move horizontally, `flip="auto"` mirrors the sprite to face the walking direction (needs
`facing` in `SOURCE.json`), and pointing phases show the same still sprite.

```bash
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py make-fixture
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py sprite-qa <sprite_dir>
.venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py generate --scenario all --sprite <sprite_dir> \
    --width 320 --height 180 --fps 10 --frames 300 --output outputs/stage3/synthetic_v2/preview_sprite --verify
```

No photographic sprite is bundled: the project data contains no person cut-out with a known alpha and
license. `make-fixture` writes a controlled, non-photographic fixture (the procedural figure on a
transparent canvas, `photographic: false`) that exercises the pipeline; results with it are not
photographic-realism results. Tests: `tests/test_synthetic_sprites.py`.

## V2 P1: AI-generated lecturer sprite set (standing, pointing, writing)

`prepare_lecturer_sprites.py` copies three AI-generated lecturer images (OpenAI image generation;
fictional person, not a photograph of a real person) unchanged into
`data/synthetic_assets/lecturer_source/`, checks their SHA-256, and writes one sprite per pose to
`data/synthetic_assets/lecturer_sprites/<pose>/` (both folders are ignored by git). The RGBA PNGs are
decoded with a small zlib-based decoder because `io.read_image` drops alpha; the decoded RGB is checked
against `io.read_image`.

Alpha (`alpha_provenance: generator_supplied`, `alpha_reviewed: false`): normalised by the generator's
opaque level (253), values below 0.125 set to 0 (removes an invisible 1-31/255 fringe that carries a
dark/reddish halo and scattered specks), largest 8-connected component kept, rounded to 8 bits. RGB is
unchanged on the retained support and zeroed elsewhere. Mean border colour bias is a diagnostic,
not proof that every hair or fingertip is halo-free. The matte has not been reviewed by a person,
so it is the definition of the synthetic person's mask, not an anatomically verified segmentation.

A directory with pose sub-folders is a sprite set (`--sprite data/synthetic_assets/lecturer_sprites`).
`MultiPoseRenderer` gives all poses the scale of `standing`, puts the feet on the same row and the
lower-body centroid (rows 40-100% of the silhouette) on `pose.x`; `PHASE_POSES` maps timeline phases
to poses (`pointing` -> pointing, `writing` -> writing, every other phase -> standing). V2 scenarios have
no writing phase because photo boards have no writing events yet, so the writing pose is prepared and
tested but not used in sequences. QA: `outputs/stage3/synthetic_v2/lecturer_sprites_qa/` (edge crops,
alpha support, `pose_sheet.png` with all poses on every board). Tests: `tests/test_synthetic_lecturer_sprites.py`.
