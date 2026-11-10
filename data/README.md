# Data

Videos and photos are **not** stored in git. Download them from the shared Drive: <!-- TODO: Drive link -->

Expected layout:

```
data/
  slides/<name>.mp4             # Stage 1: screen recordings of annotated slides
  slides/<name>.txt             #   ground truth: one slide-change frame index per line
  boards/<name>.jpg             # Stage 2: board photos, nobody in front
  lectures/<name>/video.mp4     # Stage 3: tripod video with the instructor
  lectures/<name>/reference.jpg #   same framing, nobody in front (for PSNR / SSIM)
```

Recording rules: tripod, **lock exposure and focus** on the phone, no zoom during the recording.
