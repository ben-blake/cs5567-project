#!/usr/bin/env python3
"""Run the detector over a sequence once and save every person box.

    python scripts/cache_detections.py --sequence MOT16-09
    python scripts/cache_detections.py --sequence MOT16-09 --detector-checkpoint ckpt.pt

Output: ``outputs/detections/<detector>/<sequence>.npz``. Tracking, evaluation
and rendering all read from this cache, so the detector -- by far the slowest
stage on a CPU -- runs once per sequence rather than once per experiment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS, describe_environment, get_device  # noqa: E402
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.cache import detect_sequence  # noqa: E402
from mot.detect.faster_rcnn import (  # noqa: E402
    build_pretrained_person_detector,
    load_checkpoint,
)


def cache_path(detector_name: str, sequence_name: str) -> Path:
    return PATHS.outputs / "detections" / detector_name / f"{sequence_name}.npz"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sequence", nargs="+", required=True, help="one or more sequences")
    parser.add_argument("--detector-checkpoint", type=Path, default=None)
    parser.add_argument("--name", default=None, help="cache folder; default coco or finetuned")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-score", type=float, default=0.1,
                        help="score floor kept in the cache (the tracker applies its own)")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    print(describe_environment())
    device = get_device()

    if args.detector_checkpoint:
        detector = load_checkpoint(args.detector_checkpoint)
        name = args.name or "finetuned"
    else:
        detector = build_pretrained_person_detector()
        name = args.name or "coco"
    detector.eval().to(device)

    for sequence_name in args.sequence:
        sequence = resolve_sequence(sequence_name)
        out = cache_path(name, sequence.name)
        if out.is_file():
            print(f"{sequence.name}: cached already at {out}")
            continue
        frames = list(range(1, sequence.info.seq_length + 1))[: args.max_frames]
        detections = detect_sequence(
            detector, sequence, frames, min_score=args.min_score, device=device
        )
        detections.save(out)
        print(
            f"{sequence.name}: {len(frames)} frames, {len(detections.scores)} boxes, "
            f"{detections.seconds_per_frame:.2f} s/frame on {device} -> {out}"
        )


if __name__ == "__main__":
    main()
