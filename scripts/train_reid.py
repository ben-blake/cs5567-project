#!/usr/bin/env python3
"""Train the Siamese re-identification network on MOT16 ground-truth crops.

    python scripts/train_reid.py --backbone resnet18 --epochs 20

Crops are cut from the training split; rank-1 and mAP are measured on crops
from the held-out validation sequences, whose people the network never saw.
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
from mot.data.augment import reid_transform  # noqa: E402
from mot.data.datasets import (  # noqa: E402
    ReIDIdentityBatches,
    ReIDPairDataset,
    export_mot16_crops,
    market1501_cameras,
    market1501_identities,
)
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.reid.siamese import SiameseNetwork  # noqa: E402
from mot.reid.train import (  # noqa: E402
    pair_accuracy,
    retrieval_metrics,
    train_reid,
    train_reid_batches,
)
from mot.splits import TRAIN, VALIDATION  # noqa: E402


def crop_metadata(identities: dict[int, list[Path]]) -> tuple[dict[int, str], dict[Path, int]]:
    """Scene (sequence) per identity and frame per crop, from crop paths."""
    groups = {i: paths[0].parent.name for i, paths in identities.items()}
    frames = {p: int(p.stem.split("_")[1]) for paths in identities.values() for p in paths}
    return groups, frames


def crops_for(names: list[str], root: Path) -> dict[int, list[Path]]:
    """Export (once) and index crops, one identity per (sequence, person)."""
    identities: dict[str, list[Path]] = {}
    for name in names:
        sequence = resolve_sequence(name)
        folder = root / sequence.name
        if not folder.is_dir() or not any(folder.glob("*.jpg")):
            export_mot16_crops(sequence, root)
        for path in sorted(folder.glob("*.jpg")):
            identities.setdefault(f"{name}_{path.name.split('_')[0]}", []).append(path)
    return {i: paths for i, (_, paths) in enumerate(sorted(identities.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=["small", "resnet18"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=20_000, help="pairs per epoch")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--same-scene-negatives", type=float, default=1.0,
                        help="share of negative pairs drawn from the same sequence")
    parser.add_argument("--batch-pairs", action="store_true",
                        help="identity-balanced batches with the all-pairs contrastive loss")
    parser.add_argument("--last-stride", type=int, default=2, choices=[1, 2],
                        help="ResNet-18 only: stride of the last residual stage")
    parser.add_argument("--freeze-trunk", action="store_true",
                        help="ResNet-18 only: freeze all but the last residual stage")
    parser.add_argument("--market1501", action="store_true",
                        help="add Market-1501 training identities (cross-camera positives)")
    parser.add_argument("--min-positive-gap", type=int, default=60,
                        help="minimum frames between the two crops of a positive pair")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    print(describe_environment())
    device = get_device()
    root = PATHS.data / "mot16_reid_crops"
    train_ids = crops_for(list(TRAIN), root)
    val_ids = crops_for(list(VALIDATION), root)
    print(f"train: {len(train_ids)} identities, {sum(map(len, train_ids.values()))} crops")
    print(f"val:   {len(val_ids)} identities, {sum(map(len, val_ids.values()))} crops")

    train_groups, train_frames = crop_metadata(train_ids)
    cameras: dict[Path, int] = {}
    if args.market1501:
        market = market1501_identities(PATHS.market1501)
        offset = max(train_ids) + 1
        for k, (_, paths) in enumerate(sorted(market.items())):
            train_ids[offset + k] = paths
            train_groups[offset + k] = "market1501"
        cameras = market1501_cameras([p for paths in market.values() for p in paths])
        print(f"+ Market-1501: {len(market)} identities, {len(cameras)} crops")
    val_groups, val_frames = crop_metadata(val_ids)
    train_loader = DataLoader(
        ReIDPairDataset(train_ids, transform=reid_transform(True), pairs_per_epoch=args.pairs,
                        seed=args.seed, groups=train_groups,
                        same_group_negatives=args.same_scene_negatives,
                        frames=train_frames, min_positive_gap=args.min_positive_gap,
                        cameras=cameras or None),
        batch_size=args.batch_size, num_workers=args.workers)
    # Validation pairs are always the hard kind: same scene, distant positives.
    val_loader = DataLoader(
        ReIDPairDataset(val_ids, transform=reid_transform(False), pairs_per_epoch=2000, seed=7,
                        resample_each_epoch=False, groups=val_groups, same_group_negatives=1.0,
                        frames=val_frames, min_positive_gap=60),
        batch_size=args.batch_size, num_workers=args.workers)

    model = SiameseNetwork(backbone=args.backbone, last_stride=args.last_stride)
    if args.freeze_trunk and args.backbone == "resnet18":
        # Keep ImageNet's early filters; adapt only the last stage and the head.
        for module in list(model.features.children())[:-1]:
            for param in module.parameters():
                param.requires_grad = False
    lr = args.lr or (3e-4 if args.backbone == "resnet18" else 1e-3)
    before = {"pair_accuracy": pair_accuracy(model, val_loader, device=device),
              **retrieval_metrics(model, val_ids, reid_transform(False), device=device)}
    print(f"before training: {before}")

    suffix = ("_hard_market" if args.market1501 else "_hard") + (
        "_frozen" if args.freeze_trunk else "") + ("_batch" if args.batch_pairs else "")
    out = args.out or PATHS.checkpoints / f"reid_{args.backbone}{suffix}.pt"
    if args.batch_pairs:
        per_epoch = max(1, args.pairs // 64)
        batches = ReIDIdentityBatches(train_ids, train_groups, reid_transform(True),
                                      batches=args.epochs * per_epoch, seed=args.seed)
        batch_loader = DataLoader(batches, batch_size=None, shuffle=False,
                                  num_workers=args.workers)

        def evaluate(m):
            r = retrieval_metrics(m, val_ids, reid_transform(False), device=device)
            return {"val_rank1": r["rank1"], "val_mAP": r["mAP"]}

        history = train_reid_batches(model, batch_loader, epochs=args.epochs,
                                     batches_per_epoch=per_epoch, learning_rate=lr,
                                     device=device, checkpoint_path=out, evaluate=evaluate)
        final_accuracy = pair_accuracy(model, val_loader, device=device)
    else:
        history = train_reid(model, train_loader, epochs=args.epochs, learning_rate=lr,
                             device=device, val_loader=val_loader, checkpoint_path=out,
                             log_every=0)
        final_accuracy = history[-1]["val_accuracy"]
    after = {"pair_accuracy": final_accuracy,
             **retrieval_metrics(model, val_ids, reid_transform(False), device=device)}
    print(f"after training:  {after}")

    log = out.with_suffix(".json")
    log.write_text(json.dumps({"backbone": args.backbone, "epochs": args.epochs, "lr": lr,
                               "same_scene_negatives": args.same_scene_negatives,
                               "min_positive_gap": args.min_positive_gap,
                               "market1501": args.market1501,
                               "freeze_trunk": args.freeze_trunk,
                               "batch_pairs": args.batch_pairs,
                               "last_stride": args.last_stride,
                               "pairs_per_epoch": args.pairs,
                               "parameters": sum(p.numel() for p in model.parameters()),
                               "before": before, "after": after, "history": history},
                              indent=2))
    print(f"wrote {out} and {log}")


if __name__ == "__main__":
    main()
