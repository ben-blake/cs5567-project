"""Training the Siamese re-identification network."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import get_device
from .siamese import BatchContrastiveLoss, ContrastiveLoss, SiameseNetwork, save_checkpoint


@torch.no_grad()
def pair_accuracy(
    model: SiameseNetwork,
    loader: DataLoader,
    threshold: float = 0.5,
    device: torch.device | None = None,
    max_batches: int = 20,
) -> float:
    """Fraction of pairs classified correctly at a distance threshold.

    A plain, interpretable number for the slides: 0.5 is chance.
    """
    device = device or get_device()
    model.eval().to(device)

    correct = total = 0
    for index, (a, b, label) in enumerate(loader):
        if index >= max_batches:
            break
        emb_a, emb_b = model(a.to(device), b.to(device))
        distance = torch.nn.functional.pairwise_distance(emb_a, emb_b).cpu()
        predicted_same = (distance < threshold).float()
        correct += int((predicted_same == label).sum())
        total += len(label)

    return correct / total if total else 0.0


def _crop_origin(path: Path) -> tuple[str, int | None]:
    """(sequence, frame) of an exported crop, from ``<seq>/<id>_<frame>.jpg``."""
    parts = path.stem.split("_")
    frame = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    return path.parent.name, frame


@torch.no_grad()
def retrieval_metrics(
    model: SiameseNetwork,
    identities: dict[int, list[Path]],
    transform,
    device: torch.device | None = None,
    junk_window: int = 60,
    flip: bool = False,
) -> dict[str, float]:
    """Rank-1 and mAP, every crop queried against all the others.

    Pair accuracy at one threshold says little about the tracker's actual
    question, which is "of everyone in view, who is this?". Ranking every
    other crop and asking where the true matches land answers it, and mAP
    rewards finding *all* of a person's crops, not just the easiest one
    (Zheng et al., ICCV 2015).

    Crops of the same person a few frames apart are near-duplicates: same
    pose, same background. Left in, they let even an untrained network score
    a high rank-1. Market-1501 discards same-camera matches as "junk" for
    the same reason; here, a same-identity crop from the same sequence within
    ``junk_window`` frames of the query is removed from that query's
    ranking.

    ``flip`` embeds every crop with its mirror image as well (see
    ``embed_crops``). It is recorded in the result so a flipped score is
    never mistaken for a plain one.
    """
    from PIL import Image

    from .siamese import embed_crops

    device = device or get_device()
    paths, labels = [], []
    for identity, crops in identities.items():
        if len(crops) < 2:
            continue
        paths.extend(crops)
        labels.extend([identity] * len(crops))
    batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])
    embeddings = embed_crops(model.eval(), batch, device=device, flip=flip)
    labels_t = torch.tensor(labels)

    origins = [_crop_origin(Path(p)) for p in paths]
    sequences = {name: i for i, name in enumerate(sorted({o[0] for o in origins}))}
    seq_t = torch.tensor([sequences[o[0]] for o in origins])
    frame_t = torch.tensor([o[1] if o[1] is not None else -(10**9) for o in origins])

    same_id = labels_t[:, None] == labels_t[None, :]
    near = (seq_t[:, None] == seq_t[None, :]) & (
        (frame_t[:, None] - frame_t[None, :]).abs() < junk_window
    )
    junk = same_id & near                       # includes the query itself

    similarity = (embeddings @ embeddings.T).clone()
    similarity[junk] = -float("inf")
    order = similarity.argsort(dim=1, descending=True)
    valid = ~junk.gather(1, order)
    hits = (labels_t[order] == labels_t[:, None]) & valid

    has_match = hits.any(dim=1)
    hits = hits[has_match].float()
    valid = valid[has_match].float()
    rank1 = float(hits[:, 0].mean())
    cumulative_hits = hits.cumsum(dim=1)
    ranks = valid.cumsum(dim=1).clamp(min=1)    # junk entries do not count as ranks
    precision_at_hit = (cumulative_hits / ranks) * hits
    average_precision = precision_at_hit.sum(dim=1) / hits.sum(dim=1).clamp(min=1)
    return {"rank1": rank1, "mAP": float(average_precision.mean()),
            "queries": int(has_match.sum()), "crops": len(paths),
            "identities": len(set(labels)), "junk_window": junk_window, "flip": flip}


def train_reid(
    model: SiameseNetwork,
    loader: DataLoader,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    margin: float = 1.0,
    device: torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    val_loader: DataLoader | None = None,
    log_every: int = 50,
) -> list[dict[str, float]]:
    """Train with contrastive loss. Returns per-epoch history."""
    device = device or get_device()
    model.to(device)

    criterion = ContrastiveLoss(margin=margin)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for epoch in range(epochs):
        model.train()
        running = 0.0
        batches = 0

        for step, (a, b, label) in enumerate(loader):
            a, b, label = a.to(device), b.to(device), label.to(device)

            emb_a, emb_b = model(a, b)
            loss = criterion(emb_a, emb_b, label)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running += float(loss.detach())
            batches += 1
            if log_every and step % log_every == 0:
                print(f"  epoch {epoch + 1} step {step}/{len(loader)} loss {float(loss):.4f}")

        scheduler.step()
        entry = {"epoch": epoch + 1, "loss": running / max(1, batches)}
        if val_loader is not None:
            entry["val_accuracy"] = pair_accuracy(model, val_loader, device=device)
        history.append(entry)

        message = f"epoch {epoch + 1}/{epochs} loss {entry['loss']:.4f}"
        if "val_accuracy" in entry:
            message += f" val_acc {entry['val_accuracy']:.3f}"
        print(message)

        if checkpoint_path:
            save_checkpoint(model, checkpoint_path, epoch=epoch + 1, history=history)

    return history


def train_reid_batches(
    model: SiameseNetwork,
    loader: DataLoader,
    epochs: int,
    batches_per_epoch: int,
    learning_rate: float = 3e-4,
    margin: float = 1.0,
    device: torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    evaluate=None,
) -> list[dict[str, float]]:
    """Train on identity-balanced batches with the all-pairs contrastive loss.

    ``loader`` yields ``(crops, labels)`` batches, ``epochs * batches_per_epoch``
    of them in total. ``evaluate``, if given, is called with the model after
    each epoch and its dict is merged into that epoch's history entry.
    """
    device = device or get_device()
    model.to(device)
    criterion = BatchContrastiveLoss(margin=margin)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=5e-4)
    total = epochs * batches_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, total_steps=total, pct_start=0.1)

    history: list[dict[str, float]] = []
    running, count = 0.0, 0
    model.train()
    for step, (crops, labels) in enumerate(loader, start=1):
        loss = criterion(model.forward_once(crops.to(device)), labels.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running += float(loss.detach())
        count += 1

        if step % batches_per_epoch == 0 or step == total:
            entry = {"epoch": len(history) + 1, "loss": running / max(1, count)}
            if evaluate is not None:
                entry.update(evaluate(model))
                model.train()
            history.append(entry)
            print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                            for k, v in entry.items()), flush=True)
            running, count = 0.0, 0
            if checkpoint_path:
                save_checkpoint(model, checkpoint_path, epoch=entry["epoch"], history=history)
        if step >= total:
            break
    return history
