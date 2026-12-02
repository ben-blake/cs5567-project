#!/usr/bin/env python3
"""Figures for the report and slides, from measured results only.

    python scripts/make_figures.py --results results/ --video-json .../target_7.json

Writes into ``report/figures/`` and ``slides/figures/``:

* ``final_coverage.png``      per-person coverage, midterm system vs final
* ``final_target_strip.png``  four frames of the test video around an occlusion
* ``final_detection.png``     COCO vs fine-tuned detections on a held-out frame
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.cache import SequenceDetections  # noqa: E402
from mot.eval.benchmark import load_ground_truth  # noqa: E402
from mot.viz.draw import _font  # noqa: E402

# Validated categorical slots 1 and 2 (light surface): final, midterm.
FINAL, MIDTERM = "#2a78d6", "#eb6834"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True,
})


def per_person(evaluation: dict, config: str) -> dict[tuple[str, int], float]:
    out = {}
    for seq, entry in evaluation["sequences"].items():
        for gt_id, frames, coverage, *_ in entry["configs"][config]["per_person"]:
            if frames >= 100:
                out[(seq, gt_id)] = coverage
    return out


def coverage_figure(final: dict, base: dict, out: Path) -> None:
    after = per_person(final, "+ Re-ID stitching (final)")
    before = per_person(base, "midterm (IoU + Re-ID)")
    people = sorted(after, key=lambda k: (-after[k], -before.get(k, 0)))
    x = np.arange(len(people))
    a = np.array([after[k] for k in people]) * 100
    b = np.array([before.get(k, 0.0) for k in people]) * 100

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.vlines(x, np.minimum(a, b), np.maximum(a, b), color="#b9b8b2", linewidth=0.8, zorder=1)
    ax.scatter(x, b, s=10, color=MIDTERM, zorder=2, label="Midterm system",
               edgecolors="white", linewidths=0.4)
    ax.scatter(x, a, s=10, color=FINAL, zorder=3, label="Final system",
               edgecolors="white", linewidths=0.4)
    ax.axhline(np.median(b), color=MIDTERM, linewidth=1, linestyle=(0, (3, 2)))
    ax.axhline(np.median(a), color=FINAL, linewidth=1, linestyle=(0, (3, 2)))
    ax.text(len(people) - 0.5, np.median(a) + 2, f"final median {np.median(a):.1f}%",
            ha="right", va="bottom", fontsize=7.5, color=INK)
    ax.text(len(people) - 0.5, np.median(b) - 2, f"midterm median {np.median(b):.1f}%",
            ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_xlim(-1, len(people))
    ax.set_ylim(0, 103)
    ax.set_xticks([])
    ax.set_xlabel(f"Held-out people on screen 100+ frames (n = {len(people)}), "
                  "sorted by final coverage")
    ax.set_ylabel("Frames held by one ID (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2,
              bbox_to_anchor=(1.0, 1.12))
    fig.savefig(out)
    plt.close(fig)


def detection_figure(results: Path, out: Path, sequence_name: str = "MOT16-09",
                     frame: int = 200) -> None:
    sequence = resolve_sequence(sequence_name)
    gt = load_ground_truth(sequence, {frame})
    gt_boxes = gt.targets.get(frame, (np.zeros((0, 4)), [], None))[0]
    image = Image.open(sequence.frame_path(frame)).convert("RGB")
    panels = []
    for name, label in (("coco", "COCO-pretrained"), ("finetuned", "Fine-tuned heads")):
        dets = SequenceDetections.load(results / "outputs" / "detections" / name
                                       / f"{sequence_name}.npz")
        boxes, _ = dets.for_frame(frame, min_score=0.7)
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)
        for box in gt_boxes:
            draw.rectangle([float(v) for v in box], outline=(255, 255, 255), width=3)
        for box in boxes:
            draw.rectangle([float(v) for v in box], outline=(42, 120, 214), width=5)
        font = _font(42)
        text = f"{label}: {len(boxes)} detections, {len(gt_boxes)} annotated"
        tb = draw.textbbox((0, 0), text, font=font)
        draw.rectangle([0, 0, tb[2] + 30, tb[3] + 24], fill=(0, 0, 0))
        draw.text((14, 8), text, fill=(255, 255, 255), font=font)
        panels.append(canvas.resize((960, 540)))
    strip = Image.new("RGB", (960, 1084), "white")
    strip.paste(panels[0], (0, 0))
    strip.paste(panels[1], (0, 544))
    strip.save(out)


def target_strip(video: Path, csv: Path, out: Path) -> None:
    """Four frames from the rendered video: before, during and after an occlusion."""
    import imageio_ffmpeg

    rows = [line.split(",") for line in csv.read_text().splitlines()[1:]]
    frames = [int(r[0]) for r in rows]
    interp = [int(r[6]) for r in rows]
    # Runs of interpolated frames, merging runs separated by a few detections.
    spans: list[list[int]] = []
    for frame, flag in zip(frames, interp, strict=True):
        if not flag:
            continue
        if spans and frame - spans[-1][1] <= 4:
            spans[-1][1] = frame
        else:
            spans.append([frame, frame])
    spans = sorted(spans, key=lambda s: s[0] - s[1])[:2]      # the two longest
    spans.sort()
    if len(spans) >= 2:
        (a0, a1), (b0, b1) = spans
        picks = [max(frames[0], a0 - 20), (a0 + a1) // 2, (b0 + b1) // 2,
                 min(frames[-1], b1 + 25)]
    elif spans:
        a0, a1 = spans[0]
        picks = [max(frames[0], a0 - 20), (a0 + a1) // 2, min(frames[-1], a1 + 25), frames[-1]]
    else:
        picks = list(np.linspace(frames[0], frames[-1], 4).astype(int))
    picks = sorted(set(int(p) for p in picks))

    reader = imageio_ffmpeg.read_frames(str(video))
    meta = reader.__next__()
    width, height = meta["size"]
    wanted = {p - 1 for p in picks}       # video starts at frame 1
    images = {}
    for index, raw in enumerate(reader):
        if index in wanted:
            images[index + 1] = Image.frombytes("RGB", (width, height), raw)
        if index > max(wanted):
            break
    tiles = [images[p].resize((640, int(640 * height / width))) for p in picks if p in images]
    th = tiles[0].height
    cols = 2
    sheet = Image.new("RGB", (cols * 640 + 8, ((len(tiles) + 1) // 2) * (th + 8)), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 648, (i // cols) * (th + 8)))
    sheet.save(out, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--final", default="finetuned_reid_resnet18_hard_market_batch")
    parser.add_argument("--baseline", default="coco_reid_small")
    parser.add_argument("--video-json", type=Path, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    report_dir, slide_dir = root / "report" / "figures", root / "slides" / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    ev = args.results / "outputs" / "eval"
    final = json.loads((ev / f"{args.final}.json").read_text())
    base = json.loads((ev / f"{args.baseline}.json").read_text())
    video_info = json.loads(args.video_json.read_text())
    stem = args.video_json.with_suffix("")

    coverage_figure(final, base, report_dir / "final_coverage.png")
    detection_figure(args.results, report_dir / "final_detection.png")
    target_strip(stem.with_suffix(".mp4"), stem.with_suffix(".csv"),
                 report_dir / "final_target_strip.png")
    for name in ("final_coverage.png", "final_detection.png", "final_target_strip.png"):
        shutil.copy2(report_dir / name, slide_dir / name)
    print(f"figures written for {video_info['sequence']} target {video_info['target']}")


if __name__ == "__main__":
    main()
