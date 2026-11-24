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
