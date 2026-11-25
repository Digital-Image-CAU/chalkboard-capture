"""Build the English review after compare_real_masks.py finishes all four sources."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_real_masks import REVIEW, ROOT, VIDEOS, io, stem


NOTES = {
    "clipB": "At f1200 the overlay covers more of the present instructor's striped torso in P3. "
             "At f450 the board is empty but P3 retains a left-edge patch. At f2100 and f2250 "
             "P3 also masks more exposed board. At f2250 a hand remains: not an absence sample.",
    "clipA": "At f215 both outputs include material behind the moving instructor. At f260 "
             "the instructor is absent and a central ghost remains; P3 adds a left-edge region. "
             "Do not infer interval-wide absence from sparse empty frames.",
    "short": "At f1750 and f3500 P3 extends into exposed board near the instructor. At f2500 "
             "some visible white shirt is unmasked in P3. At f2250 both show a previous-position ghost.",
    "long": "The original shrinks at f0; f1130-1131 and f1545 are green dropouts, not writing or "
            "lighting examples. Isolated sampled scenes return all True by design. Review the "
            "right-side writing at f19180 and exposed formulas below the arm at f12885. At f8390 P3 "
            "reduces the solid patch to the right of the torso but leaves speckled masking. At f410 "
            "new holes are visible inside the shirt.",
}


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>" +
            "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows) + "</table>")


def save(path, text):
    with path.open("x") as f:
        f.write(text)


STYLE = """<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1060px;
margin:2em auto}td,th{padding:.35em;border:1px solid #ccc}table{border-collapse:collapse}
img,svg{max-width:100%}</style>"""


def build(root):
    totals, checklist = [], []
    for key in VIDEOS:
        folder = root/key
        meta = json.loads((folder/"source.json").read_text())
        with (folder/"frames.csv").open() as f:
            rows = list(csv.DictReader(f))
        indices = [int(r["frame"]) for r in rows]
        assert indices == list(range(0, meta["frame_count"], 5))
        n = len(rows)
        names = ("P1_pixels", "P3_pixels", "xor_pixels")
        values = np.array([[int(r[k])/2304 for k in names] for r in rows])
        costs = [[float(r[p+"_ms"]) for r in rows] for p in ("P1", "P3")]
        rss = [json.loads((folder/p/"resources.json").read_text())["peak_process_MiB"] for p in ("P1", "P3")]
        absence = [r for r in rows if int(r["verified_absent"])]
        roi = [r for r in rows if r["writing_xyxy"]]
        summary = [n, *(f"{v:.2f}" for v in values.mean(axis=0)),
                   *(f"{np.mean(v):.1f}" for v in costs), *(f"{v:.0f}" for v in rss)]
        totals.append([f'<a href="{key}/report.html">{key}</a>', *summary])
        title = ["Frames", "P1 area %", "P3 area %", "XOR %", "P1 ms", "P3 ms", "P1 RSS MiB", "P3 RSS MiB"]
        text = (STYLE+f"<h1>{key}: paired offline review</h1><p>{meta['path']} &mdash; {meta['width']} x "
                f"{meta['height']}, {meta['fps']:.6f} fps. Every fifth original frame from 0 through "
                f"{indices[-1]} inclusive, no window resets. Scene starts after zero: {meta['boundaries']}.</p>"
                '<a href="frames.csv">Every paired measurement</a> | <a href="source.json">Manifest</a>'
                f"<p>{NOTES[key]}</p>"+table(title, [summary]))
        text += "<h2>Predicted area and disagreement</h2><p>Blue: P1; red: P3; green: XOR. X: original timeline, Y: 0-100% of the processing frame.</p>"
        text += '<svg viewBox="0 0 1000 200" style="background:#fafafa;border:1px solid">'
        for j, color in enumerate(("blue", "red", "green")):
            pts = " ".join(f"{1000*k/(n-1):.2f},{200-2*v:.2f}" for k,v in enumerate(values[:,j]))
            text += f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="1"/>'
        text += "</svg><h2>Independent evidence</h2>"
        if absence:
            text += table(["Verified absent frame", "P1 FP px", "P3 FP px"],
                          [[r["frame"], r["P1_pixels"], r["P3_pixels"]] for r in absence])
        else:
            text += "<p>No verified empty-board samples scored.</p>"
        if roi:
            text += table(["Frame", "Writing rectangle", "Area px", "P1 masked px", "P3 masked px"],
                          [[r[k] for k in ("frame","writing_xyxy","writing_pixels","P1_roi_pixels","P3_roi_pixels")] for r in roi])
        if key == "clipB":
            series = []
            for i in range(1050, 1351, 5):
                name = stem(i, meta["fps"])+".png"
                coverage = [np.mean(io.read_image(folder/p/"mask"/name)[250:262,52:64,0]) for p in ("P1","P3")]
                series.append([i, *coverage])
            with (folder/"torso_probe.csv").open("x", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame","P1_patch_fraction","P3_patch_fraction"])
                w.writerows(series)
            hits = (np.array(series)[:,1:] >= .5).sum(axis=0)
            text += (f"<p>Presence confirmed on all 61 sampled originals f1050-1350 (10.01 s between endpoints). "
                     "Small fixed torso probe [52,64) x [250,262), manually chosen on original frames; "
                     f"at least half covered: P1 {hits[0]}/61; P3 {hits[1]}/61. "
                     "This measures local persistence, not full-body quality or 15 s of stillness. "
                     '<a href="torso_probe.csv">Per-frame probe</a>.</p>')
        text += ("<p>No verified person silhouettes. Rectangles include blank board; area and XOR do not "
                 "identify which detector is right. XML speaker polygons were not used. Timing includes "
                 "mask_frame and its sample reads, not initial video decode or image export. Peak RSS includes "
                 "the mapped source grid, output encoding and runtime, not just detector state.</p>"
                 '<h2>Review frames</h2><p>Columns: original, P1, P3. Red = masked. Rows follow the links below.</p>'
                 '<img src="contact.png"><p>')
        for i in REVIEW[key]:
            name = stem(i, meta["fps"])+".png"
            text += f'<a href="comparison/{name}">f{i}</a> '
            checklist.append([key,i,f"{i/meta['fps']:.3f}",f"{key}/comparison/{name}","","","",""])
        save(folder/"report.html", text+"</p>")
    with (root/"annotation_checklist.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source","frame","seconds","comparison","presence_or_partial","torso_or_hand_miss",
                         "visible_writing_or_ghost","uncertainty"])
        writer.writerows(checklist)
    save(root/"report.html", STYLE+"<h1>Real lecture mask refinement: P1 vs P3</h1>"
         "<p>Full sequential step-5 evaluation, matched lossless 640x360 RGB source samples. "
         "Both use the same local median (+/-10 s, at most 20, target excluded), previous frame and P1 cleanup. "
         "Only P3 uses its board-reference state and true scene-end anchor. The AccessMath parent is not a fifth sample. "
         "Existing predictions and annotation polygons never enter the detectors. No segmentation accuracy claims.</p>"
         +table(["Source", *title], totals)+"<p>Area/XOR are means over scheduled frames. "
         "Times are single-run wall clock; overlapping workers and cache effects preclude precise CPU overhead comparisons.</p>"
         +"".join(f"<p><b>{k}:</b> {v}</p>" for k,v in NOTES.items())
         +'<p><a href="annotation_checklist.csv">50-frame annotation checklist</a>. Review partial exits, '
         "missed torso and exposed strokes independently before promoting P3. AccessMath: internal review only.</p>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    build(parser.parse_args().output)
