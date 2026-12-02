#!/usr/bin/env python3
"""Re-score Re-ID checkpoints on the held-out crops (rank-1, mAP, pair accuracy).

    python scripts/eval_reid.py checkpoints/reid_small.pt checkpoints/reid_resnet18.pt

Also scores each architecture untrained, so the gain from training is visible.
Writes ``outputs/eval/reid.json``.

``--flip`` ranks with mirror-image test-time augmentation (see ``embed_crops``)
and writes ``outputs/eval/reid_flip.json`` instead. Pair accuracy is computed
the same way either way, so it stays comparable with ``reid.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS, get_device  # noqa: E402
from mot.data.augment import reid_transform  # noqa: E402
from mot.data.datasets import ReIDPairDataset  # noqa: E402
from mot.reid.siamese import SiameseNetwork, load_checkpoint  # noqa: E402
from mot.reid.train import pair_accuracy, retrieval_metrics  # noqa: E402
from mot.splits import VALIDATION  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_reid import crop_metadata, crops_for  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--flip", action="store_true",
                        help="embed each crop and its mirror image (test-time augmentation)")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = get_device()
    val_ids = crops_for(list(VALIDATION), PATHS.data / "mot16_reid_crops")
    groups, frames = crop_metadata(val_ids)
    # Hard pairs: negatives from the same sequence, positives >= 60 frames apart.
    loader = DataLoader(
        ReIDPairDataset(val_ids, transform=reid_transform(False), pairs_per_epoch=2000, seed=7,
                        resample_each_epoch=False, groups=groups, same_group_negatives=1.0,
                        frames=frames, min_positive_gap=60),
        batch_size=128, num_workers=0)

    results = {}
    for path in args.checkpoints:
        trained = load_checkpoint(path)
        # Pretrained trunk (ResNet-18) or random weights (small CNN), fresh head.
        untrained = SiameseNetwork(backbone=trained.backbone, last_stride=trained.last_stride)
        for name, model in ((f"{path.stem} (untrained)", untrained), (path.stem, trained)):
            model = model.to(device).eval()
            results[name] = {
                "parameters": sum(p.numel() for p in model.parameters()),
                "pair_accuracy": pair_accuracy(model, loader, device=device, max_batches=100),
                **retrieval_metrics(model, val_ids, reid_transform(False), device=device,
                                    flip=args.flip),
            }
            print(name, json.dumps(results[name]))
    out = PATHS.outputs / "eval" / ("reid_flip.json" if args.flip else "reid.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
