"""Command-line interface.

    python -m chalkboard_capture slides lecture.mp4 -o outputs/slides
    python -m chalkboard_capture board photo.jpg -o outputs/board.png [--binarize]
    python -m chalkboard_capture video lecture.mp4 -o outputs/video [--baseline]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chalkboard_capture import io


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
    else:
        print("no slide found")


def cmd_board(args: argparse.Namespace) -> None:
    from chalkboard_capture.board.enhance import enhance_board

    out = enhance_board(io.read_image(args.input), binarize=args.binarize)
    io.write_image(args.output, out)
    print(f"written {args.output}")


def cmd_video(args: argparse.Namespace) -> None:
    from chalkboard_capture.video.pipeline import process_video

    mask_fn = None
    if args.baseline:
        from chalkboard_capture.baseline.segment import PersonSegmenter

        mask_fn = PersonSegmenter()
    keyframes = process_video(io.iter_frames(args.input, step=args.step), mask_fn=mask_fn)
    for k, (idx, img) in enumerate(keyframes):
        io.write_image(Path(args.output) / f"slide_{k:03d}_f{idx}.png", img)
    if keyframes:
        io.write_pdf(Path(args.output) / "slides.pdf", (img for _, img in keyframes))
    print(f"{len(keyframes)} slides written to {args.output} (PNG + slides.pdf)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="chalkboard_capture")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("slides", help="Stage 1: annotated slide recording -> one image per slide")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="outputs/slides")
    p.add_argument("--step", type=int, default=None, help="process one frame out of N (default: 0.5 s)")
    p.add_argument("--threshold", type=float, default=0.03, help="fraction of changed pixels for a slide change")
    p.add_argument("--min-duration", type=float, default=2.0, help="shorter segments are dropped (seconds)")
    p.set_defaults(func=cmd_slides)

    p = sub.add_parser("board", help="Stage 2: board photo -> clean board image")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="outputs/board.png")
    p.add_argument("--binarize", action="store_true")
    p.set_defaults(func=cmd_board)

    p = sub.add_parser("video", help="Stage 3: lecture video -> slides without the instructor")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="outputs/video")
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--baseline", action="store_true", help="use the neural person mask")
    p.set_defaults(func=cmd_video)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
