#!/usr/bin/env python3
"""Few-shot fine-tune the Faster R-CNN heads on the MOT16 training split.

    python scripts/train_detector.py --epochs 4 --out checkpoints/detector.pt

The backbone (ResNet-50 + FPN) stays frozen; only the region proposal network
and the box head train, as the assignment suggests. The validation sequences
in ``mot.splits`` are never seen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS, describe_environment, get_device  # noqa: E402
from mot.data.augment import DetectionTransform  # noqa: E402
from mot.data.datasets import MOT16DetectionDataset, detection_collate  # noqa: E402
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.faster_rcnn import build_model, parameter_summary  # noqa: E402
from mot.detect.train import train_detector  # noqa: E402
from mot.splits import TRAIN  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", nargs="+", default=list(TRAIN))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=PATHS.checkpoints / "detector_finetuned.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    print(describe_environment())
    sequences = [resolve_sequence(name) for name in args.sequences]
    dataset = MOT16DetectionDataset(sequences, transform=DetectionTransform(train=True),
                                    frame_stride=args.frame_stride)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, collate_fn=detection_collate)
    print(f"training on {[s.name for s in sequences]}: {len(dataset)} frames")

    model = build_model(pretrained=True, freeze_backbone=True)
    summary = parameter_summary(model)
    print(f"trainable {summary['trainable']:,} of {summary['total']:,} parameters")

    history = train_detector(model, loader, epochs=args.epochs, learning_rate=args.lr,
                             device=get_device(), checkpoint_path=args.out, log_every=100)
    log = args.out.with_suffix(".json")
    log.write_text(json.dumps({"sequences": args.sequences, "frames": len(dataset),
                               "epochs": args.epochs, "batch_size": args.batch_size,
                               "lr": args.lr, "parameters": summary, "history": history},
                              indent=2))
    print(f"wrote {args.out} and {log}")


if __name__ == "__main__":
    main()
