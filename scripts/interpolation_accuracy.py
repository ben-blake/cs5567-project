#!/usr/bin/env python3
"""Check interpolated boxes against ground truth on the held-out sequences.

    python scripts/interpolation_accuracy.py --reid-checkpoint ckpt.pt

The final video draws a dashed box through every short occlusion: a straight
line between the detections either side of the gap, not something the
detector saw. This runs the final configuration (``mot.experiment.run_final``)
on sequences with ground truth and reports how often those boxes land on the
person their track is following, next to the same measure for the track's
detected boxes. The test video has no ground truth, so this is the evidence
for how far its dashed boxes can be trusted.

Reads the detections and embeddings cached by ``scripts/cache_detections.py``
and ``scripts/evaluate_tracking.py``; writes
``outputs/eval/interpolation_<detector>_<reid>[_flip].json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS  # noqa: E402
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.cache import SequenceDetections  # noqa: E402
from mot.eval.benchmark import (  # noqa: E402
    IOU_THRESHOLD,
    InterpolationEvidence,
    interpolation_evidence,
)
from mot.experiment import run_final, run_name  # noqa: E402
from mot.splits import VALIDATION  # noqa: E402

COLUMNS = (
    ("interpolated", "interp", "d"), ("judged", "judged", "d"), ("hits", "hits", "d"),
    ("hit_rate", "hit rate", ".3f"), ("mean_iou", "mean IoU", ".3f"),
    ("median_iou", "med IoU", ".3f"), ("mean_visibility", "mean vis", ".3f"),
    ("no_person", "no person", "d"), ("person_absent", "absent", "d"),
    ("detected_hit_rate", "det hit", ".3f"), ("detected_mean_iou", "det IoU", ".3f"),
)


def table_row(name: str, summary: dict) -> str:
    cells = [f"{name:10s}"]
    for key, header, spec in COLUMNS:
        value = summary[key]
        cells.append(f"{'-' if value is None else format(value, spec):>{len(header)}s}")
    return " | ".join(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="finetuned", help="cache folder name")
    parser.add_argument("--reid-checkpoint", type=Path, required=True,
                        help="only its file name is used, to find the cached embeddings")
    parser.add_argument("--sequences", nargs="+", default=list(VALIDATION))
    parser.add_argument("--flip", action="store_true",
                        help="use embeddings computed with flip test-time augmentation")
    args = parser.parse_args()

    reid_name = args.reid_checkpoint.stem
    name = run_name(args.detector, reid_name, args.flip)
    results: dict = {"detector": args.detector, "reid": reid_name, "flip": args.flip,
                     "iou_threshold": IOU_THRESHOLD, "sequences": {}}

    # Check every cache before tracking anything, so a missing file fails at once.
    inputs = []
    for seq_name in args.sequences:
        sequence = resolve_sequence(seq_name)
        if not sequence.has_ground_truth:
            sys.exit(f"{sequence.name} has no ground truth; choose training sequences.")
        det_path = PATHS.outputs / "detections" / args.detector / f"{sequence.name}.npz"
        if not det_path.is_file():
            sys.exit(f"no cached detections at {det_path}; run scripts/cache_detections.py "
                     f"for detector {args.detector!r} first.")
        emb_path = PATHS.outputs / "embeddings" / name / f"{sequence.name}.npy"
        if not emb_path.is_file():
            how = " with flip test-time augmentation" if args.flip else ""
            sys.exit(f"no cached embeddings at {emb_path}; run scripts/evaluate_tracking.py "
                     f"--detector {args.detector} --reid-checkpoint {args.reid_checkpoint}"
                     f"{how} first, which computes and caches them.")
        inputs.append((sequence, det_path, emb_path))

    evidence = []
    print(" | ".join(["sequence  ", *(header for _, header, _ in COLUMNS)]))
    for sequence, det_path, emb_path in inputs:
        detections = SequenceDetections.load(det_path)
        embeddings = np.load(emb_path)
        if len(embeddings) != len(detections.scores):
            sys.exit(f"{emb_path} has {len(embeddings)} rows but {det_path} has "
                     f"{len(detections.scores)} boxes; the embedding cache is stale.")

        frames = list(range(1, sequence.info.seq_length + 1))
        run = run_final(detections, frames, embeddings)
        found = interpolation_evidence(sequence, run.rows, frames)
        evidence.append(found)
        results["sequences"][sequence.name] = found.summary()
        print(table_row(sequence.name, results["sequences"][sequence.name]), flush=True)

    # Pooled from the per-row values, so every row weighs the same whichever
    # sequence it came from.
    results["pooled"] = InterpolationEvidence.pooled(evidence).summary()
    print(table_row("pooled", results["pooled"]))
    print("pooled, by length of the interpolated stretch (frames):")
    for span, values in results["pooled"]["by_gap"].items():
        rate = "-" if values["hit_rate"] is None else f"{values['hit_rate']:.3f}"
        iou = "-" if values["mean_iou"] is None else f"{values['mean_iou']:.3f}"
        print(f"  {span:>8s}: judged {values['judged']:5d}  hit rate {rate}  mean IoU {iou}")

    out = PATHS.outputs / "eval" / f"interpolation_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
