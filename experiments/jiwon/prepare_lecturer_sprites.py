"""Prepare the AI-generated lecturer images as instructor sprites (standing, pointing, writing).

Run from the repository root:

    .venv/bin/python -B experiments/jiwon/prepare_lecturer_sprites.py \
        --source /Users/jiwon/Downloads/lecturer_source

Steps (all deterministic, NumPy only; files are read through the standard library and io.py):

1. Copy ``standing.png``, ``pointing.png``, ``writing.png`` (and README.txt) unchanged into
   ``data/synthetic_assets/lecturer_source/`` and check the SHA-256 of every copy. The originals are
   only read. Existing copies are kept if identical, otherwise the run stops.
2. Decode the RGBA PNGs with a small zlib-based decoder (``io.read_image`` drops the alpha channel and
   cv2 may only be imported in io.py); the decoded RGB is checked against ``io.read_image``.
3. Clean the generator-supplied alpha (see ``clean_alpha``). Preserve RGB on its support
   without blurring thin structures such as chalk and glasses; zero hidden RGB on export.
4. Write ``rgb.png`` / ``alpha.png`` / ``SOURCE.json`` per pose under
   ``data/synthetic_assets/lecturer_sprites/<pose>/`` with ``synthetic_sprites.save_sprite`` and run
   the sprite QA. QA images go to ``outputs/stage3/synthetic_v2/lecturer_sprites_qa/``.

The images are AI-generated (OpenAI image generation); they are not photographs of real people.
The alpha is the one supplied by the generator after the documented clean-up; it has NOT been
reviewed manually, so ``alpha_reviewed`` is false.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np

from chalkboard_capture import io
from chalkboard_capture.core import components, filters
from synthetic_assets import REPO_ROOT
from synthetic_board import quantize
import synthetic_sprites as sp

POSES = ("standing", "pointing", "writing")
FACING = {"standing": 0, "pointing": 1, "writing": 1}  # direction the person faces in the image
DESCRIPTION = {
    "standing": "Frontal standing lecturer, arms relaxed.",
    "pointing": "Lecturer turned to the viewer's right, right arm extended, index finger pointing right.",
    "writing": "Lecturer turned to the viewer's right, right hand raised holding a piece of chalk.",
}
SOURCE_DIR = REPO_ROOT / "data/synthetic_assets/lecturer_source"
SPRITE_DIR = REPO_ROOT / "data/synthetic_assets/lecturer_sprites"
QA_DIR = REPO_ROOT / "outputs/stage3/synthetic_v2/lecturer_sprites_qa"

LOW_ALPHA = 0.125  # normalised alpha below this is treated as transparent (invisible fringe and specks)
OPAQUE = 0.98  # normalised alpha at or above this is the opaque colour reference for the halo check


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- PNG decoding -----------------------------------------------------------------------------

def _unfilter(raw: np.ndarray, height: int, stride: int, bpp: int) -> np.ndarray:
    """Undo PNG scanline filters (types 0-4). Sub/Up are vectorised; Average/Paeth are sequential."""
    rows = raw.reshape(height, 1 + stride)
    types = rows[:, 0]
    if types.max() > 4:
        raise ValueError("invalid PNG filter type")
    data = rows[:, 1:].astype(np.int64)
    out = np.zeros((height, stride), np.uint8)
    previous = np.zeros(stride, np.int64)
    for y in range(height):
        line, kind = data[y], types[y]
        if kind == 0:
            cur = line
        elif kind == 1:
            cur = np.cumsum(line.reshape(-1, bpp), axis=0).reshape(-1) % 256
        elif kind == 2:
            cur = (line + previous) % 256
        else:
            cur_list = line.tolist()
            prev = previous.tolist()
            for i in range(stride):
                left = cur_list[i - bpp] if i >= bpp else 0
                if kind == 3:
                    cur_list[i] = (cur_list[i] + ((left + prev[i]) >> 1)) & 255
                else:
                    up, up_left = prev[i], prev[i - bpp] if i >= bpp else 0
                    p = left + up - up_left
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                    pred = left if pa <= pb and pa <= pc else up if pb <= pc else up_left
                    cur_list[i] = (cur_list[i] + pred) & 255
            cur = np.asarray(cur_list, np.int64)
        out[y] = cur
        previous = cur
    return out


def read_png_rgba(path: Path) -> tuple[np.ndarray, list[str]]:
    """Decode an 8-bit, non-interlaced RGBA PNG; returns (uint8 (H, W, 4), chunk types)."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    pos, idat, chunks, header = 8, [], [], None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if zlib.crc32(kind + body) != struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]:
            raise ValueError(f"CRC error in {kind!r} chunk of {path}")
        chunks.append(kind.decode("latin-1"))
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        pos += 12 + length
    width, height, depth, colour, _, _, interlace = header
    if (depth, colour, interlace) != (8, 6, 0):
        raise ValueError(f"{path}: only 8-bit non-interlaced RGBA PNGs are supported")
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8)
    return _unfilter(raw, height, width * 4, 4).reshape(height, width, 4), chunks


# --- Alpha clean-up and halo check ------------------------------------------------------------

def white_level(alpha: np.ndarray) -> int:
    """Most frequent alpha value in the upper range: the generator's 'fully opaque' level."""
    counts = np.bincount(alpha.ravel(), minlength=256)
    return int(128 + np.argmax(counts[128:]))


def clean_alpha(alpha_u8: np.ndarray) -> tuple[np.ndarray, dict]:
    """Normalise, drop the invisible fringe, keep the person's connected silhouette.

    1. ``a = clip(alpha / white, 0, 1)``: the generator's interior level (253) becomes opaque.
    2. ``a < LOW_ALPHA`` -> 0: removes the faint (1-31 of 255) ring and scattered specks that are
       invisible in a composite but would be counted as instructor by ``mask = alpha > 0``.
    3. Keep the largest 8-connected component of ``a > 0`` (the person); other fragments -> 0.
    4. Round to the 8-bit grid.
    """
    white = white_level(alpha_u8)
    a = np.clip(alpha_u8.astype(np.float32) / white, 0.0, 1.0)
    raw_support = int((alpha_u8 > 0).sum())
    a[a < LOW_ALPHA] = 0.0
    labels, n = components.label(a > 0, 8)
    areas = components.areas(labels, n)
    areas[0] = 0
    keep = labels == int(np.argmax(areas))
    removed_fragments = int(n - 1)
    a[~keep] = 0.0
    a = quantize(a)
    stats = {"white_level": white, "raw_nonzero_pixels": raw_support, "components_before": int(n),
             "fragments_removed": removed_fragments, "fragment_pixels_removed": int(areas.sum() - keep.sum()),
             "final_nonzero_pixels": int((a > 0).sum()), "opaque_pixels": int((a == 1.0).sum())}
    return a, stats


def edge_colour_bias(rgb: np.ndarray, alpha: np.ndarray, lo: float, hi: float) -> dict:
    """Colour of border pixels with lo <= alpha < hi relative to the opaque mean within 3 px.

    ``mean_signed`` is the per-channel bias (a coloured halo shows up as a consistent offset, e.g.
    positive red); ``mean_abs`` includes ordinary texture variation.
    """
    opaque = (alpha >= OPAQUE).astype(np.float32)
    border = (alpha >= lo) & (alpha < hi)
    weight = filters.box_mean(opaque, 3)
    near = np.stack([filters.box_mean(rgb[..., c] * opaque, 3) for c in range(3)], axis=-1)
    ok = border & (weight > 1e-6)
    if not ok.any():
        return {"pixels": 0, "mean_signed": None, "mean_abs": None}
    diff = rgb[ok] - near[ok] / weight[ok][:, None]
    return {"pixels": int(ok.sum()), "mean_signed": [round(float(v), 4) for v in diff.mean(axis=0)],
            "mean_abs": round(float(np.abs(diff).mean()), 4)}


# --- QA images ----------------------------------------------------------------------------------

def composite(rgb, alpha, background):
    return rgb * alpha[..., None] + background * (1.0 - alpha[..., None])


def regions(alpha: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
    """Inspection boxes (y0, y1, x0, x1): head/hair, highest hand, shoes, from the silhouette."""
    mask = alpha > 0
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, bottom, h = rows[0], rows[-1] + 1, rows[-1] + 1 - rows[0]
    centre = int(np.mean(np.flatnonzero(mask[top + h // 10])))
    head = (max(0, top - 10), top + h // 6, max(0, centre - h // 8), centre + h // 8)
    band = mask[top:top + int(0.6 * h)]
    rightmost = int(np.flatnonzero(band.any(axis=0))[-1])
    row = top + int(np.flatnonzero(band[:, rightmost])[0])
    hand = (max(0, row - h // 12), row + h // 12, max(0, rightmost - h // 6), rightmost + 10)
    shoes = (bottom - h // 10, min(mask.shape[0], bottom + 6), max(0, cols[0] - 6), cols[-1] + 6)
    left_hand_row = top + int(0.52 * h)
    left_cols = np.flatnonzero(mask[left_hand_row])
    lower_hand = (left_hand_row - h // 14, left_hand_row + h // 14, max(0, left_cols[0] - 10), left_cols[0] + h // 8)
    return {"head_hair": head, "raised_or_right_hand": hand, "left_hand": lower_hand, "shoes": shoes}


def write_qa(pose: str, raw_rgba: np.ndarray, sprite: sp.Sprite) -> dict:
    """Before/after crops on dark and light boards, and the full alpha comparison."""
    QA_DIR.mkdir(parents=True, exist_ok=True)
    raw_rgb = raw_rgba[..., :3].astype(np.float32) / 255
    raw_a = raw_rgba[..., 3].astype(np.float32) / 255
    dark = np.array([0.16, 0.19, 0.18], np.float32)
    light = np.array([0.88, 0.88, 0.85], np.float32)
    tiles, names = [], []
    for name, (y0, y1, x0, x1) in regions(sprite.alpha).items():
        row = []
        for bg in (dark, light):
            for rgb, a in ((raw_rgb, raw_a), (sprite.rgb, sprite.alpha)):
                crop = composite(rgb[y0:y1, x0:x1], a[y0:y1, x0:x1], bg)
                row.append(crop)
        mask_crop = np.repeat((sprite.alpha[y0:y1, x0:x1] > 0)[..., None], 3, axis=2).astype(np.float32)
        row.append(mask_crop)
        h = max(t.shape[0] for t in row)
        row = [np.pad(t, ((0, h - t.shape[0]), (0, 4), (0, 0)), constant_values=0.5) for t in row]
        tiles.append(np.concatenate(row, axis=1))
        names.append(name)
    width = max(t.shape[1] for t in tiles)
    sheet = np.concatenate([np.pad(t, ((0, 6), (0, width - t.shape[1]), (0, 0)), constant_values=0.5) for t in tiles])
    io.write_image(QA_DIR / f"{pose}_edges.png", sheet)
    support = np.stack([raw_a > 0, sprite.alpha > 0, (raw_a > 0) & ~(sprite.alpha > 0)], axis=-1).astype(np.float32)
    io.write_image(QA_DIR / f"{pose}_alpha_support.png", np.concatenate(
        [np.repeat(raw_a[..., None], 3, axis=2), np.repeat(sprite.alpha[..., None], 3, axis=2), support], axis=1)[::2, ::2])
    return {"regions": names, "edges": f"{pose}_edges.png", "alpha_support": f"{pose}_alpha_support.png"}


# --- Main -------------------------------------------------------------------------------------

def copy_sources(source: Path) -> dict:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in [f"{p}.png" for p in POSES] + ["README.txt"]:
        src, dst = source / name, SOURCE_DIR / name
        if not src.is_file():
            raise FileNotFoundError(f"{src} not found")
        digest = sha256(src)
        if dst.exists():
            if sha256(dst) != digest:
                raise FileExistsError(f"{dst} exists with different content; not overwriting")
        else:
            shutil.copy2(src, dst)
        if sha256(dst) != digest:
            raise OSError(f"copy of {src} does not match the original")
        copied[name] = {"original": str(src), "copy": str(dst.relative_to(REPO_ROOT)), "sha256": digest}
    return copied


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("/Users/jiwon/Downloads/lecturer_source"))
    parser.add_argument("--force", action="store_true", help="overwrite existing sprite directories")
    args = parser.parse_args(argv)

    copied = copy_sources(args.source)
    readme = (SOURCE_DIR / "README.txt").read_text()
    if "AI-generated" not in readme or "OpenAI image generation" not in readme:
        raise ValueError("README.txt does not describe the images as AI-generated with OpenAI image generation")
    report = {"sources": copied, "poses": {}}
    for pose in POSES:
        out = SPRITE_DIR / pose
        if out.exists() and any(out.iterdir()) and not args.force:
            raise FileExistsError(f"{out} is not empty; pass --force to overwrite")
        source_png = SOURCE_DIR / f"{pose}.png"
        rgba, chunks = read_png_rgba(source_png)
        reference = io.read_image(source_png)
        if not np.array_equal(rgba[..., :3].astype(np.float32) / np.float32(255.0), reference):
            raise ValueError(f"decoded RGB of {source_png} differs from io.read_image")
        rgb = rgba[..., :3].astype(np.float32) / np.float32(255.0)
        alpha, alpha_stats = clean_alpha(rgba[..., 3])
        raw_alpha = rgba[..., 3].astype(np.float32) / np.float32(white_level(rgba[..., 3]))
        halo = {"removed_fringe_0_to_low": edge_colour_bias(rgb, np.where(alpha > 0, alpha, np.clip(raw_alpha, 0, 1)),
                                                            1e-6, LOW_ALPHA),
                "kept_border_low_to_opaque": edge_colour_bias(rgb, alpha, LOW_ALPHA, OPAQUE)}
        source = sp.SpriteSource(
            name=f"ai_lecturer_{pose}", title=f"AI-generated lecturer, {pose} pose",
            author="OpenAI image generation (generated at the project user's request on 2026-11-24)",
            license="AI-generated output; use governed by the OpenAI terms of use. Team-internal use until the team "
                    "decides on redistribution.",
            url=f"local://data/synthetic_assets/lecturer_source/{pose}.png", redistributable=False,
            alpha_provenance="generator_supplied", alpha_reviewed=False, photographic=False, person_height_m=1.75,
            facing=FACING[pose], model_generated=True, source_type="AI-generated photorealistic image", pose=pose,
            alpha_processing=(
                f"normalise by the generator's opaque level ({alpha_stats['white_level']}/255), clip to [0, 1]",
                f"set alpha < {LOW_ALPHA} to 0 (faint fringe and specks)",
                "keep the largest 8-connected component of alpha > 0",
                "round alpha to the 8-bit grid",
                "Straight RGB preserved where final alpha > 0; zero RGB where final alpha = 0",
            ),
            notes=f"{DESCRIPTION[pose]} Fictional person generated by an image model, not a photograph of a real "
                  f"person. Source PNG sha256 {copied[f'{pose}.png']['sha256']}; PNG chunks {sorted(set(chunks))} "
                  "('caBX' is an embedded C2PA content-credential chunk). Alpha not reviewed manually.")
        sp.save_sprite(out, rgb, alpha, source)
        sprite = sp.load_sprite(out)
        if not np.array_equal(sprite.alpha, alpha):
            raise RuntimeError("saved alpha differs from the cleaned alpha")
        quality = sp.sprite_quality(sprite)
        sp.check_quality(quality)
        qa = write_qa(pose, rgba, sprite)
        report["poses"][pose] = {
            "sprite": str(out.relative_to(REPO_ROOT)), "size": list(rgba.shape[1::-1]), "chunks": sorted(set(chunks)),
            "alpha_cleanup": alpha_stats, "edge_colour_bias": halo,
            "quality": quality, "qa_images": qa, "sha256": sprite.sha256,
        }
        print(f"{pose}: {out.relative_to(REPO_ROOT)} fragments removed {alpha_stats['fragments_removed']}, "
              f"support {alpha_stats['raw_nonzero_pixels']} -> {alpha_stats['final_nonzero_pixels']} px, "
              f"removed-fringe bias {halo['removed_fringe_0_to_low']['mean_signed']}, "
              f"kept-border bias {halo['kept_border_low_to_opaque']['mean_signed']}")
    QA_DIR.mkdir(parents=True, exist_ok=True)
    (QA_DIR / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"report: {(QA_DIR / 'preparation_report.json').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
