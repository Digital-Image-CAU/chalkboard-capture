"""Command-line interface.

    python -m chalkboard_capture slides lecture.mp4 -o outputs/slides
    python -m chalkboard_capture board photo.jpg -o outputs/board.png [--binarize] [--corners=x1,y1,...,x4,y4 | --select | --no-select]
    python -m chalkboard_capture video lecture.mp4 -o outputs/video [--mask offline|rolling|baseline]

Write the corners with "=" (--corners=-40,40,...): a value starting with "-" after a
space is read by argparse as another option. Negative coordinates are needed when the
board is cut by the photo frame, which is exactly when the automatic detection fails.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chalkboard_capture import io


def run_ocr(args: argparse.Namespace, images: list[tuple[str, np.ndarray]], folder: Path) -> None:
    """--ocr: write the text of each output image next to it (skipped without a model)."""
    if not args.ocr:
        return
    from chalkboard_capture import ocr

    if not ocr.available():
        print("OCR skipped: set OCR_URL and OCR_MODEL (see chalkboard_capture/ocr.py)")
        return
    n = ocr.write_texts(images, folder)
    print(f"OCR: {n}/{len(images)} images transcribed" + (f" -> {folder / 'text.md'}" if n else ""))


def cmd_slides(args: argparse.Namespace) -> None:
    from chalkboard_capture.slides.detect import extract_slides

    fps = io.video_info(args.input).fps or 30.0
    step = args.step or max(1, round(fps / 2))  # one sample every 0.5 s
    slides = extract_slides(
        io.iter_frames(args.input, step=step),
        threshold=args.threshold,
        min_frames=round(args.min_duration * fps),
    )
    for k, s in enumerate(slides):
        io.write_image(Path(args.output) / f"slide_{k:03d}_f{s.end}.png", s.image)
        print(f"slide {k:3d}: frames {s.start:6d}-{s.end:6d}  ({s.start / fps:7.1f}s - {s.end / fps:7.1f}s)")
    if slides:
        pdf = Path(args.output) / "slides.pdf"
        io.write_pdf(pdf, (s.image for s in slides))
        print(f"{len(slides)} slides written to {args.output} (PNG + {pdf.name})")
        run_ocr(args, [(f"slide_{k:03d}_f{s.end}", s.image) for k, s in enumerate(slides)], Path(args.output))
    else:
        print("no slide found")


def parse_corners(text: str) -> np.ndarray:
    """'x1,y1,x2,y2,x3,y3,x4,y4' (pixels, any order) -> (4, 2) array.

    Corners outside the photo (negative or past the size) are allowed: on the command
    line, pass them as --corners=-40,40,... (with '=') so argparse does not take
    '-40,...' for an option.
    """
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("corners must be numbers") from None
    if len(values) != 8:
        raise argparse.ArgumentTypeError("corners need 8 numbers: x1,y1,x2,y2,x3,y3,x4,y4")
    return np.array(values).reshape(4, 2)


def cmd_board(args: argparse.Namespace) -> None:
    from chalkboard_capture.board.enhance import enhance_board
    from chalkboard_capture.board.rectify import find_corners, rectify

    img = io.read_image(args.input)
    # Typed corners, else clicked ones (--select), else detected, clicked on failure.
    if args.corners is not None:
        corners = args.corners
    elif args.select:
        corners = io.select_points(img)
    else:
        corners = find_corners(img, ask_user=None if args.no_select else io.select_points)
    if corners is None:
        print("no board corners: the photo is enhanced as it is")
    else:
        try:
            # Straighten the board before enhancing it.
            img = rectify(img, corners)
        except ValueError as error:
            # Impossible corners (the same corner clicked twice, 3 points on a line):
            # no homography exists. Keep the photo instead of showing a traceback.
            print(f"cannot use these corners ({error}): the photo is enhanced as it is")
    out = enhance_board(img, binarize=args.binarize)
    io.write_image(args.output, out)
    print(f"written {args.output}")
    output = Path(args.output)
    run_ocr(args, [(output.stem, out)], output.parent)


def cmd_video(args: argparse.Namespace) -> None:
    from chalkboard_capture.eval.evaluate import make_mask_fn
    from chalkboard_capture.video.pipeline import process_video

    method = "baseline" if args.baseline else args.mask
    mask_fn = make_mask_fn(method, args.input, step=args.step, preset=args.preset)
    fps = io.video_info(args.input).fps or 30.0
    keyframes = process_video(
        io.iter_frames(args.input, step=args.step), mask_fn=mask_fn, threshold=args.threshold,
        min_age=round(args.min_age * fps),
    )
    for k, (idx, img) in enumerate(keyframes):
        io.write_image(Path(args.output) / f"slide_{k:03d}_f{idx}.png", img)
    if keyframes:
        io.write_pdf(Path(args.output) / "slides.pdf", (img for _, img in keyframes))
    print(f"{len(keyframes)} slides written to {args.output} (PNG + slides.pdf)")
    run_ocr(args, [(f"slide_{k:03d}_f{idx}", img) for k, (idx, img) in enumerate(keyframes)], Path(args.output))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="chalkboard_capture")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("slides", help="Stage 1: annotated slide recording -> one image per slide")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="outputs/slides")
    p.add_argument("--step", type=int, default=None, help="process one frame out of N (default: 0.5 s)")
    p.add_argument("--threshold", type=float, default=0.03, help="fraction of changed pixels for a slide change")
    p.add_argument("--min-duration", type=float, default=2.0, help="shorter segments are dropped (seconds)")
    p.add_argument("--ocr", action="store_true",
                   help="also transcribe the output with the vision model at OCR_URL / OCR_MODEL "
                        "(optional, skipped when not set or unreachable)")
    p.set_defaults(func=cmd_slides)

    p = sub.add_parser("board", help="Stage 2: board photo -> clean board image")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="outputs/board.png")
    p.add_argument("--binarize", action="store_true")
    # Three ways to get the corners: only one may be chosen (argparse rejects the
    # others, e.g. --select --no-select).
    corners = p.add_mutually_exclusive_group()
    corners.add_argument("--corners", type=parse_corners, metavar="X1,Y1,...,X4,Y4",
                         help="board corners in the photo (pixels, any order); "
                              "use --corners=X1,... (with '=') when a value is negative")
    corners.add_argument("--select", action="store_true",
                         help="click the 4 board corners instead of detecting them")
    corners.add_argument("--no-select", action="store_true",
                         help="never open the click window (batch runs): when detection "
                              "fails, the photo is enhanced as it is")
    p.add_argument("--ocr", action="store_true",
                   help="also transcribe the output with the vision model at OCR_URL / OCR_MODEL "
                        "(optional, skipped when not set or unreachable)")
    p.set_defaults(func=cmd_board)

    p = sub.add_parser("video", help="Stage 3: lecture video -> slides without the instructor")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="outputs/video")
    p.add_argument("--step", type=int, default=5, help="use every N-th frame (default: 5)")
    p.add_argument("--mask", choices=("offline", "rolling", "baseline"), default="offline",
                   help="instructor mask: offline = classical, looks before and after each "
                        "frame (default); rolling = classical, past frames only, needs a "
                        "warm-up; baseline = DeepLabV3 person segmentation (needs torch)")
    p.add_argument("--preset", choices=("P1", "P3"), default="P1",
                   help="offline mask preset: P3 keeps an instructor who stands still out of the "
                        "board, but holds every processed frame in memory (~0.7 MB each)")
    p.add_argument("--baseline", action="store_true", help="same as --mask baseline")
    p.add_argument("--threshold", type=float, default=0.02,
                   help="minimum change between two output boards (fraction of the board)")
    p.add_argument("--min-age", type=float, default=20.0,
                   help="seconds writing must stay on the board for its disappearance to count as "
                        "an erasure (ignores instructor ghosts the mask missed; default: 20)")
    p.add_argument("--ocr", action="store_true",
                   help="also transcribe the output with the vision model at OCR_URL / OCR_MODEL "
                        "(optional, skipped when not set or unreachable)")
    p.set_defaults(func=cmd_video)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
