# Chalkboard Note Capture

Digital Image Processing — Team Project 02 (Chung-Ang University, 2026)

Remove the instructor from lecture recordings and turn board content into clean slides.

## Stages

1. **Annotated slides (MVP)** — detect slide changes in a recording of annotated slides and export the final annotated state of each slide.
2. **Single board image** — board detection, perspective correction, illumination normalization and adaptive thresholding on a photo of a board.
3. **Video with the instructor** — instructor mask, masked background accumulation and keyframe extraction to recover the full board.

A pretrained person-segmentation model serves as a neural-network baseline for comparison.

## Tech

Python + NumPy. The image processing algorithms are implemented by the team. OpenCV is used for image/video I/O only. PyTorch is used for the baseline only.
