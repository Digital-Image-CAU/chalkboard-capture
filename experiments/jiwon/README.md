# Instructor Mask Module: Implementation, Evaluation, and Integration

## Project overview

Chalkboard Note Capture is a four-person Digital Image Processing project at
Chung-Ang University. It aims to recover board content hidden by an instructor
and export clean images when the board state changes. This document covers the
**Stage 3 Instructor Mask module**, not completion of the entire Stage 3 pipeline.

The implementation scope is `core/morphology.py`, `core/components.py`, and
`video/mask.py`, with dedicated tests and the experiment scripts in this folder.
Stage 2 can reuse grayscale morphology for illumination estimation and connected
components for binary stroke cleanup. Stroke masks use True for strokes; Stage 3
masks use True for instructor candidates. Instructor area thresholds should not be
applied to thin writing without separate validation.

All image-processing code uses Python and NumPy. Video/image I/O is delegated to
`chalkboard_capture/io.py`; OpenCV reference algorithms appear only in tests.
Inputs follow the project convention: float32 RGB in [0, 1]. Final masks are bool
arrays of shape (H, W), with True marking pixels to exclude from accumulation.

## Implementation

- **Separable morphological min/max filtering:** `erode` and `dilate` apply
  horizontal and vertical shifted slices with edge padding. Shape and dtype are
  preserved for bool masks and float32 grayscale images. `opening` and `closing`
  retain their original composition and interfaces.
- **Run-length-based connected-component labeling:** horizontal True runs are
  matched against runs in the preceding row. A two-pass Union-Find with path
  halving and union by rank resolves equivalences. The output uses continuous
  int32 labels in raster order, background 0, and exact 4/8-connectivity.
  All-False and all-True inputs have fast paths. Existing `areas`, `remove_small`,
  `keep_largest`, and `fill_holes` semantics are retained.
- **Temporal Median background estimation:** `median_background` computes a
  channelwise median over time and returns float32. The public function validates
  inputs and does not modify the supplied stack. Course approval for `np.median`
  remains pending.
- **Background and frame differencing:** `difference_mask` uses the maximum
  absolute RGB-channel difference and a strict `> threshold` comparison. Two
  grayscale work arrays replace full RGB difference temporaries.
- **Mask refinement:** `clean_mask` applies opening, closing, small-component
  removal, hole filling, and safety dilation, in that order. The minimum area is
  `max(1, ceil(H * W * min_area_ratio))`. Multiple sufficiently large components
  are retained. Hole filling uses 4-connected background regions.
- **Rolling InstructorMasker:** samples earlier input calls, caches the median,
  ORs background/frame differences, and applies default cleanup. Only a changed
  sample buffer triggers a new median. Current samples affect subsequent calls.
- **OfflineInstructorMasker:** obtains past and future samples through an external
  random-access reader. The default D2 background uses up to 20 samples within
  +/-10 seconds, excluding the current frame. Background/frame differences are
  ORed and refined using P1 or P2. Only the most recent sample-set median is cached.
- **Scene boundaries and bounded LRU:** optional original-index scene boundaries
  constrain background samples and frame differences. The LRU stores at most
  `cache_size` processed RGB frames; the full video is never retained.

## Team integration guide

### Rolling usage and initial policy

The existing public interface remains
`InstructorMasker(window=30, sample_every=10, threshold=0.12)`.
It samples successful calls 1, 11, ... and uses default cleanup 5/25/.01/15.
All masks are True until a complete window has been collected; normal processing
starts on the following call, call 292 with defaults. These masks indicate
warmup, not successful instructor detection. Call counts are not source indices.

Run examples from the repository root with `.venv/bin/python` after installing the
project in editable mode and obtaining data from the shared Drive.

```python
from itertools import islice
from chalkboard_capture import io
from chalkboard_capture.video.mask import InstructorMasker

video = "data/stage3/accessmath/clips/clipA_static_board.mp4"
masker = InstructorMasker()
frames = io.iter_frames(video, step=5)
try:
    for index, frame in islice(frames, 3):
        mask = masker(frame)  # These first three outputs are warmup masks.
        io.write_image(f"outputs/stage3/mask/rolling_example/f{index:04d}.png", mask)
finally:
    frames.close()
```

### Offline API and frame-reader contract

A separate class keeps the causal Rolling interface unchanged and makes future
frame access explicit:

```text
OfflineInstructorMasker(
    frame_reader, *, fps, frame_count,
    step=5, start=0, stop=None, preset="P1",
    radius_seconds=10.0, max_samples=20, cache_size=24,
    processing_size=(640, 360), scene_boundaries=(),
)
```

- `frame_reader(index)` must return `(actual_original_index, frame)` from one
  immutable video. Pixels and native shape must match the input stream. The
  reader may reuse its own buffer, but must not mutate caller-owned input arrays.
- Use the actual source FPS, including fractional rates; do not round 29.97 to 30.
- Output calls follow `range(start, stop, step)`; stop is exclusive and None means
  `frame_count`. Keep the stream and masker start/stop/step consistent.
- Background samples come from the entire source on phase `start % step`, clipped
  to the time radius and scene. Output start/stop do not restrict background
  access. The current frame is excluded; `max_samples` must be between 1 and 20.
- Prefer `mask_frame(index, frame)` for explicit indices. It rejects omitted,
  repeated, or reordered indices. The caller must tag pixels honestly. For an
  initial output after index 0, the previous grid frame is also read when valid
  and in the same scene, even if outside the output range.
- `masker(frame)` supports `mask_fn`. It additionally reads the expected native
  frame and compares pixels. Identical-frame omissions cannot be detected from
  pixels alone; use explicit indices when strict identity is required.
- Invalid inputs or reader failures do not advance output order or previous-frame
  state. Valid sample-cache entries may remain after a failed attempt. Retry the
  same index after resolving the failure.
- Use a new instance for each video. Instances are mutable and not thread-safe.

Diagnostic properties are `next_frame_index` (None when exhausted),
`processed_count`, `timeline`, `settings`, `cache_info`, `last_sample_indices`, and
`last_background`. `sample_indices(index)` returns the planned original indices.
Dictionaries are copies; `last_background` is a copy at the processing resolution.

### P1/P2 and resolution policy

| Preset | Threshold | Opening | Closing | Minimum area ratio | Dilation |
|---|---:|---:|---:|---:|---:|
| P1: default validated preset | .12 | 3 | 9 | .01 | 5 |
| P2: stronger region preservation | .12 | 1 | 15 | .02 | 5 |
| P3: experimental board reference, P1 base cleanup | .12 | 3 | 9 | .01 | 5 |

P2's opening size 1 is an identity operation. Select a preset when constructing a
new object; runtime setting changes are not part of the API. The opt-in offline
`preset="P3"` uses P1 cleanup plus a scene-local board reference. This is **not**
the historical lower-threshold parameter sweep also called P3. P1 remains the default.

P3 learns pixels that are stable across processed observations and corroborated
by an ordinary same-scene end frame or by the local median outside P1. Neither
the end frame nor the first frame is assumed clean. A thick component in the
tracked/P1 region needs current board contrast and either motion in P1 or overlap
with an acquired component. Where no reliable reference exists P3 retains P1.
Previously tracked pixels can veto P1 on a confirmed return to the reference.
The end observation costs at most one extra reader request per scene. A cut
discards all state. Unseen board, camera motion, broad edits, and similar board
and clothing colors remain ambiguous.

Reproduce the separate native-resolution, step-5 comparison from the repository root:

```sh
.venv/bin/python -B experiments/jiwon/evaluate_mask_refinement.py \
  --output outputs/stage3/mask_refinement/reproduction \
  outputs/stage3/synthetic_v2/full/stationary_long outputs/stage3/synthetic_v2/preview/moving_long \
  outputs/stage3/synthetic/{writing,erasing,lecture,leaving,low_contrast,illumination}
.venv/bin/python -B experiments/jiwon/evaluate_mask_refinement.py --memory-only \
  --output outputs/stage3/mask_refinement/memory_reproduction outputs/stage3/synthetic_v2/full/stationary_long
```

Each run requires fresh scenario output directories. `summary.csv` contains pooled
pixel metrics, the longest GT-present/zero-TP run on the sampling grid (seconds),
FP after the last visible instructor, and masked visible added-chalk pixel counts
relative to the initial board. Contamination uses the existing final stable board
segment proxy, not an actual reconstruction. Timing covers `mask_frame`, including
reader calls but excluding GT analysis and target decoding. Scene board-state
bytes count the retained anchor even when also cached; `memory.csv` separately
measures traced peak allocations, including reader temporaries. `comparison.png`
shows frame, GT, P1, P2, P3 from left to right (green TP, red FP, blue FN).

The default processing size is `(width, height) = (640, 360)`. NumPy
nearest-neighbor indexing resizes inputs and samples; the bool result is mapped
back to the native input shape. A 1920x1080 frame therefore returns a (1080, 1920)
mask. Preserve aspect ratio to avoid distortion. Nearest-neighbor sampling may
alias thin strokes and is not evidence of validation at every resolution.

For custom processing sizes, each kernel radius `r = size // 2` is scaled by
`s = min(width / 640, height / 360)`, rounded with `floor(r*s + .5)`, and converted
back to odd size `2*r + 1`. Threshold and area ratio remain unchanged. P1 at
320x180 uses 3/5/.01/3. Use 640x360 to reproduce the evaluated presets.

### Actual-video example

This processes f140/f145, with backgrounds sampled from the surrounding source.
The simple reader opens/closes the existing I/O iterator per request. It is
correct but random seeking can dominate runtime.

```python
from pathlib import Path
from chalkboard_capture import io
from chalkboard_capture.video.mask import OfflineInstructorMasker

video = Path("data/stage3/accessmath/clips/clipA_static_board.mp4")
info = io.video_info(video)

def frame_reader(index):
    source = io.iter_frames(video, start=index, stop=index + 1)
    try:
        return next(source)
    except StopIteration as error:
        raise EOFError(f"Missing original frame {index}") from error
    finally:
        source.close()

masker = OfflineInstructorMasker(
    frame_reader, fps=info.fps, frame_count=info.frame_count,
    start=140, stop=150, step=5, preset="P1", cache_size=24,
)
frames = io.iter_frames(video, start=140, stop=150, step=5)
try:
    for index, frame in frames:
        mask = masker.mask_frame(index, frame)
        assert mask.shape == frame.shape[:2] and mask.dtype == bool
        io.write_image(f"outputs/stage3/mask/offline_smoke/mask_P1_f{index:04d}.png", mask)
finally:
    frames.close()
```

### mask_fn, scene boundaries, and accumulation

The following definition uses the preceding reader, info, and video variables and
matches the current pipeline API:

```python
from functools import partial
from chalkboard_capture.video.pipeline import process_video

offline_mask_fn = OfflineInstructorMasker(
    frame_reader, fps=info.fps, frame_count=info.frame_count,
    step=5, start=0, preset="P1",
)
run_pipeline = partial(process_video, mask_fn=offline_mask_fn, enhance=False)
# After the team implements accumulation and keyframes:
# keyframes = run_pipeline(io.iter_frames(video, start=0, step=5))
```

`BoardAccumulator.update` and `select_keyframes` are still unimplemented in this
working tree. The final pipeline call cannot run yet; `enhance=False` only skips
Stage 2 enhancement. The standalone mask loop above is executable.

`scene_boundaries` accepts strictly increasing original indices marking scene
starts. Endpoints 0 and `frame_count` may be included or omitted. Intervals are
[start, end); a boundary frame belongs to the new scene. Background samples and
previous-frame differences never cross a boundary. For example, pass
`scene_boundaries=cut_indices` to the constructor, where `cut_indices` contains
externally verified scene starts. No scene detector was added or modified.
Output stop is not a scene boundary.

Offline processing uses available samples at clip edges without Rolling warmup.
If no sample remains after excluding the target, it returns all True. Even a full
sample set does not guarantee an unoccluded board. Accumulation must copy only
where mask is False and leave all-True pixels unknown. Agree with the accumulator
owner on `known` handling, scene resets, board-state changes, and copying mutable
board outputs. CLI options and scene detection remain with their respective owners.

## Latest test results

The final language-update validation passed with **418 passed, 4 skipped**.
The four skips are existing unimplemented primitives. Four additional optional
regression tests require local experiment artifacts; without them, those tests
also skip. Synthetic contract tests do not require video data.

Saved optimization comparisons contain **113 matching output/label checks**,
including exact int32 raster-order label values and component counts. Actual
native-resolution f140/f145 masks also matched pixel for pixel with
`np.testing.assert_array_equal`. These are output-preservation checks, not
instructor-detection accuracy scores. The final documentation update does not
rerun large video experiments or benchmarks.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_offline_mask.py tests/test_mask_optimization.py -q -rs
git diff --check
```

## Performance optimization

The measured changes were row-run Union-Find, two grayscale difference work
arrays, and in-place median partitioning of an owned temporary stack. Cached
samples and external inputs remain unchanged. Public `median_background` retains
its validation and input-immutability contract. Morphology and public interfaces
were preserved; reader/LRU policy was not redesigned.

| Measurement | Recorded result |
|---|---:|
| clean_mask, 640x360 | 46.0x speedup |
| clean_mask, 1280x720 | 60.1x speedup |
| clean_mask, 1920x1080 | 66.3x speedup |
| difference_mask, 1920x1080 | 3.85x speedup |
| Reader-excluded adapter time | 45.1% reduction |
| Offline median additional traced allocation | 59.7 MiB to 6.9 MiB |
| Actual-video peak RSS | 573.7 MiB to 503.3 MiB |
| Actual-video mean complete adapter call | 7.59 s to 8.30 s |

Primitive measurements used synthetic structured masks and saved clipA f140 data,
with two repetitions per condition, morphology size 5, and cleanup 3/9/.01/5.
Uniform labeling used one repetition. Public median tests used five
brightness-shifted actual RGB frames. Synthetic Offline trials used two runs of
three frames at each native size, always processing at 640x360.

The actual-video comparison used only f140/f145, one run per version, with the
same P1, samples, step=5, processing size, and cache 24. Reader-excluded timing is
adapter time minus measured reader time, not an isolated CPU benchmark. The
median allocation probe used a 20-frame 640x360 stack allocated before tracing;
its reported additional allocation is not total RSS. cProfile ran separately.

**Total video-processing speed did not improve in this measurement.** Higher I/O
time outweighed compute savings. Memory did not decrease at every resolution:
mixed-operation worker RSS increased at 720p/1080p. A fragmented 4-connected
checkerboard was about 19% slower in one supplementary run. No universal speed or
memory improvement, statistical significance, or real-time capability is claimed.

The default 24-frame RGB sample cache occupies at most 66,355,200 bytes (63.3 MiB)
at 640x360. A 20-frame owned stack adds about 52.7 MiB. The optimized Offline path
partitions that stack in place instead of making another full-stack median copy;
smaller median/output temporaries still exist. Sample references may retain frames
evicted from the LRU during the current calculation. Array working space is
O((cache_size + max_samples) * processing_pixels), plus CCL storage. This is not a
strict process-RSS bound: native inputs/outputs, decoder buffers, and allocator
behavior are additional costs. Only the latest identical sample set reuses its
median; random access and new median calculations remain important costs.

## Experimental evaluation

### Paired board-reference P3 review on real videos

From the repository root, use a fresh output directory. This processes the
entire source timeline, not just the contact-sheet frames:

```sh
out=outputs/stage3/mask_refinement/real_video_reproduction
for clip in clipB clipA short long; do
  .venv/bin/python -B experiments/jiwon/compare_real_masks.py "$clip" --output "$out" || exit 1
done
.venv/bin/python -B experiments/jiwon/report_real_masks.py --output "$out"
```

The lossless 640x360 grid matches the production nearest-neighbor sampling map
for these integer-scale sources. Timings exclude source preparation and image
export. The board-writing rectangles include background; torso-patch coverage is
not silhouette coverage. The short green dropouts in LectureMath Long are
isolated identically for both presets. Keep AccessMath materials internal.

### Final decision: keep P1 as the default

The accepted offline P3 is the board-reference implementation from `286a72c`.
Its detector SHA-256 matches the four saved real-video source manifests:
`9fe07023bedc081aee21d53c685b58370884e3efd0d6f445b71c0182fd9645e8`.
Neither of the following rejected candidates is part of that implementation.

**Synthetic benchmark.** The eight saved V1/V2 scenarios provide exact person
masks. Each preset processed the same 384 scheduled frames, with full history
and native processing size: V2 `stationary_long` is 640x360 at 30 fps and the
available `moving_long` preview is 320x180 at 10 fps. Use `validated/`, not
intermediate runs, under `outputs/stage3/mask_refinement/`.

| Metric | P1 | P2 | P3 |
|---|---:|---:|---:|
| Pooled person IoU, all eight scenarios | .370699 | .371303 | .682610 |
| Recall during the 15 s stationary phase | 0 | 0 | .999997 |
| Moving-phase IoU, `moving_long` | .619146 | .633400 | .760455 |
| Visible added-chalk pixels masked (125111 pixel observations) | 78308 | 90095 | 56987 |
| `low_contrast` pooled IoU | .020353 | 0 | .018177 |

**Real-video review.** Each preset processed 5844 identical scheduled frames:
AccessMath clipB (480), clipA (312), LectureMath Short (721), Long (4331).
The AccessMath parent was not counted separately. In clipB f1050-1350 the
existing torso probe was at least half covered in 17/61 frames with P1 and
61/61 with P3. This is a 10 s writing interval, not 15 s of complete stillness.
The trade-off was visible after departure: across four verified empty clipB
frames FP pixels increased from 20598 (P1) to 25419 (P3); across eight empty
clipA frames they increased from 6508 to 9965. At clipB f2250 the exposed
writing rectangle was masked over 166 vs 994 of 3572 pixels. A hand is still
visible at the left edge, so this is not an absent frame or a stroke-level
error count. On LectureMath Short, P3 also extended onto exposed board at
f1750 and f3500. Larger masks can preserve a torso and obscure writing at the
same time. Do not rank real-video segmentation accuracy by predicted area.

**Why two proposed fixes were rejected.**

| Candidate | Improvement | Acceptance failure |
|---|---|---|
| Final release veto | Empty clipB f450 fell from 6788 to 6642 FP pixels; the f1200 torso probe stayed covered. | Synthetic writing FN increased from 39938 to 43745 and erasing FN from 2447 to 6533. Matching stored board and end-frame colors is not proof of absence. |
| Component validation | Empty clipB f450 fell from 6788 to 0 FP pixels; synthetic stationary recall was unchanged. | Moving-phase IoU fell from .760455 to .756412. The gate removed 1490 additional instructor pixel observations on `moving_long` and did not improve the f2250 writing rectangle. |

The strict expected failure in `tests/test_offline_mask.py` records the remaining
cleanup/release defect; it is not evidence that the final veto shipped.
`component_validation.py` and its candidate-only tests are isolated research
artifacts, not dependencies of the detector or of the accepted benchmarks.

**Assets and evidence.** The reproduction commands above require locally
available inputs (see [synthetic data](SYNTHETIC_DATA.md)); they do not download
the videos. Keep generated frames, videos, measurements and HTML under the
Git-ignored `outputs/` tree. Use `validated/` and `validated_memory/` for the
accepted synthetic run, `real_video/report.html` for the paired real review,
and `release_veto/decision.txt` and `component_validation/decision.txt` for the
negative results, all relative to `outputs/stage3/mask_refinement/`.
AccessMath excerpts are from the same lecture, not independent lectures;
its source notice limits use to internal testing. Preserve LectureMath attribution
as recorded in `data/stage3/lecturemath/SOURCES.txt`. LectureMath board binaries
are not person masks, and speaker polygon semantics and frame alignment are
unverified. The 50-frame annotation checklist is a review queue, not ground truth.

### Historical background and parameter sweeps
These experiments used representative frames, not fully annotated mask sequences.
Visual observations and descriptive mask areas are separate from runtime and
memory measurements. No IoU, Precision, Recall, or Accuracy was computed without
instructor ground truth. Board reference/binary images are not person masks.

| Method | Background policy |
|---|---|
| A | Rolling, window 10, sample_every 3 |
| B | Rolling, window 15, sample_every 6 |
| C | Fixed median of 30 samples across the whole clip |
| D1 / D2 / D3 | Local bidirectional median within +/-5 /10 /15 seconds, up to 20 samples |
| E1 / E2 | Separate past/future 10-second medians, up to 10 samples each; OR / AND their differences |

D/E exclude the target; both include the previous-input difference before cleanup.
The later comparison corrects historical C sample/target overlaps with leave-one-out
sampling and preserves original C outputs. E uses the available side when one
side is missing. All new methods use future frames and are offline.

- **AccessMath clipA/clipB:** C reduced instructor ghosts and torso omissions on
  the relatively static clipA board, but retained persistent ghosts on clipB with
  changing writing. A absorbed stationary instructors; B prolonged ghosts.
  D2 was selected as a cross-clip compromise between shorter-window omissions and
  longer-window ghosts, not as a solution to every failure. D1/E2 could miss a
  visible torso, including clipB f2100; low absent-frame area alone is insufficient.
- **Threshold and morphology tuning:** thresholds .08/.10/.12/.15/.18 and each
  morphology parameter were varied individually, followed by three candidate
  combinations. P1 retains stronger stroke rejection. P2 preserves some body
  regions through opening1/closing15, but can increase absent-frame masking and
  discard small components through area ratio .02. P2 is optional, not universally
  superior. The historical lower-threshold "P3" is not the board-reference preset.
- **LectureMath Short/Long:** ten Short and seven Long representatives tested
  different instructor/board/lighting conditions. P1 generally masked less writing;
  P2 recovered some missing head/torso regions. Long f0 exposed contamination from
  an edited introduction, motivating external scene boundaries. No absent-instructor
  interval was established in the selected scout frames. Baseline used the actual
  Rolling class with default cleanup, so Baseline/P differences are not attributable
  solely to the background method.
- **Cross-dataset conclusion:** retain Rolling for causal input and use D2/P1 as
  the conservative offline starting point, with P2 for separately reviewed cases.
  No instructor ground truth or verified LectureMath speaker-polygon alignment
  supports a quantitative segmentation ranking.
- **Benchmarking:** output equality and runtime/memory measurements support the
  targeted optimizations above, with I/O and fragmented-mask limitations retained.

## Reproduction instructions

Commands below describe reproduction; they were not rerun during language cleanup.
Use the repository root and `.venv/bin/python`. Scripts use macOS/Linux `resource`
for RSS and some sibling imports, so run the files directly as shown. They may
write to existing output paths: archive historical outputs before rerunning them.
Videos, sample caches, and generated outputs stay outside Git and must be obtained
from the team Drive or regenerated. Historical `observations.md` files were authored
separately; scripts do not recreate the human visual review notes.

Required video paths:

```text
data/stage3/accessmath/clips/clipA_static_board.mp4
data/stage3/accessmath/clips/clipB_writing.mp4
data/stage3/lecturemath/chalk_short_spring_2B-uTNvJCb0.mp4
data/stage3/lecturemath/chalk_long_matrix_inverse_0nRtui_rJnU.mp4
```

### 1. Initial actual-video experiment

With clipA data installed, this can run without previous outputs. It requires
1920x1080 input, uses integer 3:1 decimation, and processes at most 60 inputs.
The production cleanup remains 5/25/.01/15; 3/9/.01/5 is a separate diagnostic.

```bash
.venv/bin/python -B experiments/jiwon/test_instructor_mask.py
```

Output: `outputs/stage3/mask/clipA/`.

### 2. A/B/C comparisons

These can run from a new clone with data and the installed project, without
previous outputs. clipA comparison is independent of the initial experiment.
Both clips are expected to be 1920x1080 with the fixed representative indices.

```bash
.venv/bin/python -B experiments/jiwon/compare_background.py
.venv/bin/python -B experiments/jiwon/compare_clipB_background.py --scout
.venv/bin/python -B experiments/jiwon/compare_clipB_background.py
```

Outputs: `outputs/stage3/mask/clipA_background_comparison/` and
`outputs/stage3/mask/clipB_background_comparison/`. clipB scout is optional because
its reviewed representative selection is already encoded in the script.

### 3. D/E bidirectional comparison

Run both A/B/C comparisons first, or restore their complete output folders.
This script reuses their summaries, rows, and representative images. Video files
are also required. It prepares sample PNG caches and compares only representatives.

```bash
.venv/bin/python -B experiments/jiwon/compare_bidirectional_background.py
```

Outputs: `outputs/stage3/mask/clipA_bidirectional/` and
`outputs/stage3/mask/clipB_bidirectional/`. These include the D2 inputs used by
subsequent tuning and benchmarks.

### 4. Parameter tuning

First generate or restore both bidirectional folders, including `sample_cache`,
`sample_plan.json`, `summary.json`, `metrics.csv`, and representative D2 outputs.
Original videos are needed to save unannotated native frames. The historical
morphology stage used threshold 0.10; the final comparison also included 0.12.
Run phases in this order:

```bash
.venv/bin/python -B experiments/jiwon/tune_mask_parameters.py --phase prepare
.venv/bin/python -B experiments/jiwon/tune_mask_parameters.py --phase threshold
.venv/bin/python -B experiments/jiwon/tune_mask_parameters.py --phase morphology --threshold 0.10
```

Before the final phase, save the following exact JSON as
`outputs/stage3/mask/parameter_tuning/final_candidates.json` when reproducing the
experiment. Preserve any existing historical file rather than overwriting it.

```json
[
  {
    "label": "C1_balanced",
    "parameters": {"threshold": 0.10, "open_size": 3, "close_size": 15, "min_area_ratio": 0.02, "dilate_size": 5}
  },
  {
    "label": "C2_preserve_body",
    "parameters": {"threshold": 0.10, "open_size": 1, "close_size": 15, "min_area_ratio": 0.02, "dilate_size": 5}
  },
  {
    "label": "C3_conservative_threshold",
    "parameters": {"threshold": 0.12, "open_size": 1, "close_size": 15, "min_area_ratio": 0.02, "dilate_size": 5}
  }
]
```

```bash
.venv/bin/python -B experiments/jiwon/tune_mask_parameters.py --phase final --threshold 0.10 --candidates outputs/stage3/mask/parameter_tuning/final_candidates.json
.venv/bin/python -B experiments/jiwon/tune_mask_parameters.py --phase report
```

Outputs: `outputs/stage3/mask/parameter_tuning/clipA/` and `clipB/`, with shared
phase measurements in the parent folder. Existing configurations reuse cached
masks and historical timings; a rerun is not automatically a fresh benchmark.
Manual annotation inputs remain unannotated and are not ground truth.

### 5. LectureMath validation

Validation can run with the two videos alone, without AccessMath outputs. Scout
also needs `data/stage3/lecturemath/groundtruth/<name>/segments.xml` and
`keyframes/<xml_index>.png`, where name is `chalk_short_spring` or
`chalk_long_matrix_inverse`. Restore those annotation folders before scout.

```bash
.venv/bin/python -B experiments/jiwon/validate_lecturemath.py --phase scout --clip short
.venv/bin/python -B experiments/jiwon/validate_lecturemath.py --phase validate --clip short
.venv/bin/python -B experiments/jiwon/validate_lecturemath.py --phase scout --clip long
.venv/bin/python -B experiments/jiwon/validate_lecturemath.py --phase validate --clip long
```

Outputs: `outputs/stage3/mask/lecturemath_validation/short/` and `long/`.
XML AbsTime interpreted as milliseconds provides candidate local frame times,
not verified segmentation alignment. XML frame numbers exceed the local video
range in some cases. Binary writing masks and unverified speaker polygons are
never used as instructor ground truth.

### 6. Performance benchmark

This is **not self-contained in a new clone**. It requires clipA, the saved
`outputs/stage3/mask/clipA_bidirectional/f0140/` input, D2 raw/background PNGs, and
an authentic pre-optimization snapshot restored under
`outputs/stage3/mask/benchmark/reference/`:

```text
reference/morphology.py
reference/components.py
reference/mask.py
reference/manifest.json
```

The manifest maps `morphology`, `components`, and `mask` to objects with `path`
(current project source path) and `sha256` (snapshot hash). Paths are relative to
the repository root in the recorded manifest. Obtain the preserved snapshot and
manifest from the experiment archive; the script does not create them. Do not
substitute current optimized files for the before snapshot. The original Git
baseline contains stubs and cannot reconstruct the completed pre-optimization
implementation. Keep all snapshot files and original measurements intact.

The complete reproduction sequence, after preparing a separate working copy of
these required artifacts, is:

```bash
.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label before --reference
.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label after
.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label before --reference --worker memory
.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label after --worker memory
.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase compare
```

Output: `outputs/stage3/mask/benchmark/`. The memory workers are required by the
final report. Compare also requires before/after results at all three resolutions,
actual-video masks/profiles, and the reference manifest. With saved complete
results and the snapshot installed, compare regenerates reports without rerunning
video processing. It still writes report files; do not run it over the original
archive during documentation-only work. Source differences in newly generated
reports may now include English wording changes in addition to optimization.

## Existing output language audit

Historical outputs remain unchanged. The following 20 text files contain Korean
and need separate English versions before use as English submission artifacts.
All paths below are relative to `outputs/stage3/mask/`:

| Folder | Files |
|---|---|
| `clipA/` | `report.html`, `observations.md` |
| `clipA_background_comparison/` | `report.html`, `observations.md` |
| `clipB_background_comparison/` | `report.html`, `observations.md` |
| `clipA_bidirectional/` | `report.html`, `observations.md` |
| `clipB_bidirectional/` | `report.html`, `observations.md` |
| `parameter_tuning/clipA/` | `report.html`, `observations.md` |
| `parameter_tuning/clipB/` | `report.html`, `observations.md` |
| `lecturemath_validation/short/` | `report.html`, `observations.md` |
| `lecturemath_validation/long/` | `report.html`, `observations.md` |
| `benchmark/` | `report.html`, `report.md` |

The experiment scripts now emit English report descriptions on future runs.
Do not rerun experiments just to translate historical reports: English companion
files such as `report.en.html` and `observations.en.md` can be created later from
copies of existing text while keeping numerical values, paths, images, and
originals intact. No companion files are created in this update. Comparison
images are assembled from image/mask panels without programmatically drawn text;
no exhaustive OCR audit of lecture content or image metadata is claimed.

## Known limitations and review requests

- Stationary instructors can occupy a pixel in most samples and be absorbed into
  any median background, including D2. Ghosts and torso/head/hand omissions remain.
- Changed writing, large equations, and low-contrast body regions can respectively
  cause false masks or missed instructor pixels. Small instructors and detached
  hands can be removed by area thresholds, especially P2's ratio .02.
- Without external scene boundaries, different shots can mix, producing nearly
  full-frame masks as observed in the LectureMath Long introduction.
- Random seeking is an I/O bottleneck. The generic reader contract prevents
  assuming a particular decoder or batching strategy. The callable path performs
  an additional native-frame read for validation.
- Instructor ground-truth masks are unavailable. Representative-frame visual
  inspection and mask areas do not establish segmentation accuracy.
- Confirm course acceptance of `np.median` and CCL loops with the team lead/TA.
  README permits a CCL exception on downscaled masks; CONTRIBUTING does not state
  that exception. The current implementation loops over rows/runs and labels;
  permissibility is not assumed.
- Full team pipeline integration is unverified while accumulation, keyframes, and
  Stage 2 enhancement remain unfinished in this working tree. Confirm all-True/
  `known` handling, scene resets, index schedules, and reader ownership with the
  responsible teammates. Other owners' files were not changed.
