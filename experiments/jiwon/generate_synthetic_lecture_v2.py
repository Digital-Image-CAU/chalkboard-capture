"""Generate Synthetic Lecture V2 (P0) data and the board-asset contact sheet.

Run from the repository root:

    # Compare the selected board photographs (crop, ground-truth board, sample frame, mask)
    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py assets

    # Small preview: 320x180, 10 fps, 30 s
    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py generate --scenario all \
        --width 320 --height 180 --fps 10 --frames 300 --output outputs/stage3/synthetic_v2/preview

    # Full length: 640x360, 30 fps, 30 s, with bit-exact re-render verification
    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py generate --scenario stationary_long \
        --output outputs/stage3/synthetic_v2/full --verify

    # Sprites: write the non-photographic test fixture, then use any sprite directory
    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py make-fixture
    .venv/bin/python -B experiments/jiwon/generate_synthetic_lecture_v2.py generate --scenario all \
        --sprite outputs/stage3/synthetic_v2/sprite_fixtures/fixture_procedural_figure \
        --width 320 --height 180 --fps 10 --frames 300 --output outputs/stage3/synthetic_v2/preview_sprite --verify

Outputs are written under outputs/ (ignored by git). Non-empty scenario folders are refused unless
--force is given; files are then overwritten but never deleted.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from time import perf_counter

import numpy as np

from chalkboard_capture import io
from generate_synthetic_lecture import write_preview, write_report
import synthetic_lecture as sl
import synthetic_lecture_v2 as v2
import synthetic_sprites as sp
from synthetic_assets import ASSETS, REJECTED, load_board

TILE_W, TILE_H = 320, 180


def write_sprite_qa(directory: Path) -> Path:
    """sprite_qa.png (RGB | alpha | RGB over a checkerboard | alpha > 0) and sprite_quality.json."""
    sprite = sp.load_sprite(directory)
    quality = sp.sprite_quality(sprite)
    h, w = sprite.alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    checker = np.where(((yy // 16 + xx // 16) % 2)[..., None] == 0, 0.8, 0.55).astype(np.float32) * np.ones(3, np.float32)
    a = sprite.alpha[..., None]
    over = sprite.rgb * a + checker * (1 - a)
    panels = [sprite.rgb, np.repeat(a, 3, axis=2), over, np.repeat(sprite.mask[..., None], 3, axis=2).astype(np.float32)]
    io.write_image(Path(directory) / "sprite_qa.png", np.concatenate(panels, axis=1))
    report = {"source": sprite.source.to_dict(), "sha256": sprite.sha256, "quality": quality}
    try:
        sp.check_quality(quality)
        report["quality_check"] = "passed"
    except ValueError as error:
        report["quality_check"] = f"failed: {error}"
    (Path(directory) / "sprite_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return Path(directory) / "sprite_qa.png"


def write_pose_sheet(sprite_set: Path, width: int, height: int, output: Path) -> Path:
    """Rows = boards, columns = poses (+ mirrored pointing), all at the same x and feet line.

    Each tile shows the composite with the ground-truth mask outline (red) and the anchor column
    (yellow); a stable body position across columns means pose switches cause no jump. Writes a JSON
    summary of the per-pose anchor, feet row and silhouette size next to the image.
    """
    sprites = sp.load_sprite_set(sprite_set)
    rows, summary = [], {}
    for background in ASSETS:
        board, _ = load_board(background, width, height)
        config = v2.SyntheticConfigV2(width=width, height=height, background=background, sprite=str(sprite_set))
        height_px, feet_y = v2.sprite_geometry(config, sprites[sp.DEFAULT_POSE].source.person_height_m)
        renderer = sp.MultiPoseRenderer(sprites, height_px)
        x = 0.4 * width
        tiles = []
        for name, facing in [(n, 1) for n in sprites] + [("pointing", -1)]:
            pose = sl.Pose(x=x, feet_y=feet_y, height=height_px, facing=facing, sprite_pose=name)
            alpha, prem, _ = renderer(pose, (height, width))
            frame = sl.quantize(board * (1 - alpha[..., None]) + prem)
            mask = alpha > 0
            edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
            frame[edge] = [1.0, 0.0, 0.0]
            frame[:, int(round(x))] = [1.0, 0.9, 0.0]
            tiles.append(frame)
            prepared, x0, y0 = renderer.placement(pose)
            summary.setdefault(background, {})[f"{name}{'_mirrored' if facing < 0 else ''}"] = {
                "offset": [x0, y0], "anchor_x": round(prepared.anchor_x, 2), "foot_row": prepared.foot_row,
                "silhouette_px": [int(prepared.alpha.shape[1]), prepared.height_px], "mask_pixels": int(mask.sum())}
        rows.append(np.concatenate([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=1.0) for t in tiles], axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet = np.concatenate(rows, axis=0)
    io.write_image(output, sheet[::2, ::2] if width > 400 else sheet)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return output


def _tile(image: np.ndarray) -> np.ndarray:
    """Fit an image into a TILE_W x TILE_H tile (area resize, letterboxed in dark grey)."""
    from synthetic_assets import area_resize

    h, w = image.shape[:2]
    scale = min(TILE_W / w, TILE_H / h)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    tile = np.full((TILE_H, TILE_W, 3), 0.15, np.float32)
    y0, x0 = (TILE_H - nh) // 2, (TILE_W - nw) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = area_resize(image, nh, nw)
    return tile


def _draw_box(image: np.ndarray, box, color=(1.0, 0.1, 0.1), thickness: int = 4) -> np.ndarray:
    out = image.copy()
    x0, y0, x1, y1 = box
    c = np.array(color, np.float32)
    out[y0:y0 + thickness, x0:x1] = c
    out[y1 - thickness:y1, x0:x1] = c
    out[y0:y1, x0:x0 + thickness] = c
    out[y0:y1, x1 - thickness:x1] = c
    return out


def make_asset_sheet(out: Path, width: int = 640, height: int = 360, seed: int = 0) -> Path:
    """Per selected asset: source with crop box | ground-truth board | sample frame | mask overlay."""
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    for name, asset in ASSETS.items():
        board_image, provenance = load_board(name, width, height)
        source = io.read_image(asset.file)
        thickness = max(2, source.shape[1] // 300)
        source_tile = _tile(_draw_box(source, provenance["effective_crop"], thickness=thickness))
        config = v2.SyntheticConfigV2(width=width, height=height, frame_count=90, fps=30.0, seed=seed, background=name)
        plan = v2.build_plan_v2("moving_long", config, v2.PhotoBoard(board_image, provenance))
        sample = next(item for k, item in enumerate(sl.iter_synthetic_frames(plan)) if k == 45)
        overlay = sample.frame.copy()
        overlay[sample.mask] = 0.5 * overlay[sample.mask] + np.array([0.5, 0.0, 0.0], np.float32)
        tiles = [source_tile, _tile(board_image), _tile(sample.frame), _tile(overlay)]
        io.write_image(out / "tiles" / f"{name}_board.png", board_image)
        io.write_image(out / "tiles" / f"{name}_sample.png", sample.frame)
        rows.append(np.concatenate(tiles, axis=1))
        records.append({**provenance, "mean_rgb": [float(v) for v in board_image.mean(axis=(0, 1))]})
    sheet = np.concatenate(rows, axis=0)
    io.write_image(out / "contact_sheet.png", sheet)
    (out / "assets.json").write_text(json.dumps({"selected": records, "rejected": REJECTED}, indent=2) + "\n")

    body = "".join(
        f"<tr><td>{k + 1}</td><td>{escape(r['name'])}</td><td>{escape(r['kind'])}</td><td>{escape(r['license'])}</td>"
        f"<td>{'yes' if r['redistributable'] else 'no (team-internal only)'}</td>"
        f"<td><a href=\"{escape(r['source_page'])}\">{escape(r['source_title'])}</a></td>"
        f"<td>{escape(r['path'])}<br>crop {r['effective_crop']} of {r['source_size']}</td>"
        f"<td>{escape(r['notes'])}</td><td><code>{r['sha256'][:16]}</code></td></tr>" for k, r in enumerate(records))
    rejected = "".join(f"<tr><td>{escape(p)}</td><td>{escape(reason)}</td></tr>" for p, reason in REJECTED.items())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Board assets for Synthetic Lecture V2</title>
<style>body{{font-family:sans-serif;margin:24px}}table{{border-collapse:collapse;margin:8px 0;font-size:13px}}
td,th{{border:1px solid #bbb;padding:3px 7px;text-align:left;vertical-align:top}}th{{background:#f0f0f0}}</style>
<h1>Board assets for Synthetic Lecture V2</h1>
<p>Rows follow the table order. Columns: source photo with the crop (red box), clean-board ground truth at
{width}x{height}, a sample frame with the procedural instructor, and the ground-truth mask overlay (red).
Writing already on a photographed board is part of the fixed clean-board reference; no erased background is estimated.
Every asset was checked against its saved source/license file before use. No asset was downloaded for this step.</p>
<img src="contact_sheet.png" style="max-width:100%">
<h2>Selected assets</h2>
<table><tr><th>Row</th><th>Name</th><th>Kind</th><th>License</th><th>Redistributable</th><th>Source</th><th>File and crop</th>
<th>Notes</th><th>SHA-256 (prefix)</th></tr>{body}</table>
<p>Attribution is required for CC BY and CC BY-SA images if generated images are shared outside the team;
CC BY-SA derivatives must keep the same license. The AccessMath frame has no stated license and must not be redistributed.</p>
<h2>Inspected and rejected</h2><table><tr><th>File</th><th>Reason</th></tr>{rejected}</table>
</html>
"""
    (out / "assets.html").write_text(html)
    return out / "assets.html"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("assets", help="contact sheet of the selected board photographs")
    p.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic_v2/assets"))
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("make-fixture", help="write the non-photographic procedural sprite fixture and its QA sheet")
    p.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic_v2/sprite_fixtures/fixture_procedural_figure"))
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("sprite-qa", help="QA sheet and quality report of an existing sprite directory")
    p.add_argument("sprite", type=Path)

    p = sub.add_parser("pose-sheet", help="all poses of a sprite set at the same position on every board (alignment check)")
    p.add_argument("sprite_set", type=Path)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic_v2/lecturer_sprites_qa/pose_sheet.png"))

    p = sub.add_parser("generate", help="generate V2 scenarios")
    p.add_argument("--scenario", nargs="+", default=["all"], choices=("all",) + v2.SCENARIOS)
    p.add_argument("--frames", type=int, default=900)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--background", choices=sorted(ASSETS), default=v2.SyntheticConfigV2.background)
    p.add_argument("--noise-sigma", type=float, default=0.003)
    p.add_argument("--edge-width", type=float, default=1.0)
    p.add_argument("--sprite", default="", help="sprite directory (rgb.png, alpha.png, SOURCE.json); default: procedural figure")
    p.add_argument("--sprite-flip", choices=v2.SPRITE_FLIPS, default="auto")
    p.add_argument("--sprite-scale", type=float, default=1.0, help="multiplier on the board-calibrated person height")
    p.add_argument("--output", type=Path, default=Path("outputs/stage3/synthetic_v2/full"))
    p.add_argument("--suffix", default="", help="appended to the scenario folder name")
    p.add_argument("--video", action="store_true", help="also write lecture.mp4 (lossy preview)")
    p.add_argument("--verify", action="store_true", help="re-render and compare every stored file bit for bit")
    p.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "assets":
        if args.output.exists() and any(args.output.iterdir()) and not args.force:
            raise FileExistsError(f"{args.output} is not empty; pass --force to overwrite")
        print(f"asset report: {make_asset_sheet(args.output)}")
        return
    if args.command == "make-fixture":
        if args.output.exists() and any(args.output.iterdir()) and not args.force:
            raise FileExistsError(f"{args.output} is not empty; pass --force to overwrite")
        rgb, alpha, source = sp.make_procedural_fixture(args.height)
        sp.save_sprite(args.output, rgb, alpha, source)
        print(f"fixture: {args.output}; QA: {write_sprite_qa(args.output)}")
        return
    if args.command == "sprite-qa":
        print(f"QA: {write_sprite_qa(args.sprite)}")
        return
    if args.command == "pose-sheet":
        print(f"pose sheet: {write_pose_sheet(args.sprite_set, args.width, args.height, args.output)}")
        return

    config = v2.SyntheticConfigV2(width=args.width, height=args.height, frame_count=args.frames, fps=args.fps,
                                  seed=args.seed, background=args.background, noise_sigma=args.noise_sigma,
                                  edge_width=args.edge_width, sprite=str(args.sprite), sprite_flip=args.sprite_flip,
                                  sprite_scale=args.sprite_scale)
    scenarios = v2.SCENARIOS if "all" in args.scenario else tuple(dict.fromkeys(args.scenario))
    for scenario in scenarios:
        directory = args.output / f"{scenario}{args.suffix}"
        start = perf_counter()
        meta = v2.save_sequence_v2(scenario, config, directory, video=args.video, force=args.force)
        generated = perf_counter() - start
        write_preview(directory)
        write_report(directory)
        still = meta["longest_still_interval"]
        line = (f"{scenario}: {config.frame_count} frames ({config.duration:.1f} s) at {config.width}x{config.height}, "
                f"background {config.background}, longest still interval {still['seconds']:.2f} s, "
                f"generated in {generated:.1f} s")
        if args.verify:
            start = perf_counter()
            report = v2.verify_saved_sequence(directory)
            line += f", verification {'PASSED' if report['all_passed'] else 'FAILED'} in {perf_counter() - start:.1f} s"
            if not report["all_passed"]:
                raise SystemExit(f"{line}\n{json.dumps(report, indent=2)}")
        print(f"{line}\n  -> {directory}/report.html")


if __name__ == "__main__":
    main()
