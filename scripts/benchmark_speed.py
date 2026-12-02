#!/usr/bin/env python3
"""Time each stage of the final pipeline on one sequence.

    python scripts/benchmark_speed.py --sequence MOT16-09 \
        --detector-checkpoint ckpt/detector_finetuned.pt --reid-checkpoint ckpt/reid.pt

Runs detection, embedding and tracking from scratch (no caches) and writes
``outputs/eval/speed_<device>.json`` with seconds per frame for each stage and
the hardware it ran on. ``--flip`` times embedding with mirror-image test-time
augmentation (two forward passes per crop) and writes
``speed_<device>_flip.json`` instead.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS, get_device  # noqa: E402
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.cache import detect_sequence  # noqa: E402
from mot.detect.faster_rcnn import load_checkpoint as load_detector  # noqa: E402
from mot.experiment import embed_detections, run_final  # noqa: E402
from mot.reid.siamese import load_checkpoint as load_reid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequence", default="MOT16-09")
    parser.add_argument("--detector-checkpoint", type=Path, required=True)
    parser.add_argument("--reid-checkpoint", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--flip", action="store_true",
                        help="embed each crop and its mirror image (test-time augmentation)")
    args = parser.parse_args()

    device = get_device()
    sequence = resolve_sequence(args.sequence)
    frames = list(range(1, sequence.info.seq_length + 1))[: args.max_frames]
    detector = load_detector(args.detector_checkpoint).eval().to(device)
    reid = load_reid(args.reid_checkpoint).eval().to(device)

    detect_sequence(detector, sequence, frames[:5], device=device, progress=False)   # warm-up
    detections = detect_sequence(detector, sequence, frames, min_score=0.1, device=device,
                                 progress=False)
    started = time.perf_counter()
    embeddings = embed_detections(reid, sequence, detections, min_score=0.3, device=device,
                                  progress=False, flip=args.flip)
    embed = (time.perf_counter() - started) / len(frames)
    run = run_final(detections, frames, embeddings)
    track = run.tracker_seconds / len(frames)

    detect = detections.seconds_per_frame
    result = {
        "sequence": sequence.name,
        "frames": len(frames),
        "resolution": [sequence.info.im_width, sequence.info.im_height],
        "detect_seconds_per_frame": detect,
        "embed_seconds_per_frame": embed,
        "track_seconds_per_frame": track,
        "frames_per_second": 1.0 / (detect + embed + track),
        "flip": args.flip,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    out = PATHS.outputs / "eval" / f"speed_{device.type}{'_flip' if args.flip else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
