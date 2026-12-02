"""Rank-1 / mAP must not be inflated by near-duplicate crops."""

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from mot.reid.train import retrieval_metrics


class ColourEmbedder(torch.nn.Module):
    """Embeds a crop by its mean colour channel pattern: a stand-in model."""

    embedding_dim = 3

    def forward_once(self, x):
        return F.normalize(x.mean(dim=(2, 3)) + 1e-3, dim=1)


def to_tensor(image):
    return torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1).float() / 255


def make_crops(tmp_path, colour_of):
    folder = tmp_path / "MOT16-XX"
    folder.mkdir()
    identities = {}
    for identity in range(3):
        for frame in (1, 2, 300):
            path = folder / f"{identity:04d}_{frame:06d}.png"
            Image.new("RGB", (8, 16), colour_of(identity, frame)).save(path)
            identities.setdefault(identity, []).append(path)
    return identities


def test_perfect_embedding_scores_one(tmp_path):
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    identities = make_crops(tmp_path, lambda i, f: palette[i])
    result = retrieval_metrics(ColourEmbedder(), identities, to_tensor,
                               device=torch.device("cpu"))
    assert result["rank1"] == 1.0 and abs(result["mAP"] - 1.0) < 1e-6


def test_near_duplicates_do_not_count(tmp_path):
    # Frames 1 and 2 of a person look identical to each other but frame 300
    # looks like somebody else. Only the far match may be scored, and it is
    # wrong, so rank-1 must be 0 for those queries -- not 1 via the twin.
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]

    def colour(identity, frame):
        return palette[identity] if frame < 300 else palette[(identity + 1) % 3]

    identities = make_crops(tmp_path, colour)
    result = retrieval_metrics(ColourEmbedder(), identities, to_tensor,
                               device=torch.device("cpu"), junk_window=60)
    assert result["rank1"] == 0.0


class CountingEmbedder(ColourEmbedder):
    """Counts forward passes, to show whether the flip reached the model."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward_once(self, x):
        self.calls += 1
        return super().forward_once(x)


def test_retrieval_metrics_accepts_flip(tmp_path):
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    identities = make_crops(tmp_path, lambda i, f: palette[i])
    cpu = torch.device("cpu")

    plain_model, flipped_model = CountingEmbedder(), CountingEmbedder()
    plain = retrieval_metrics(plain_model, identities, to_tensor, device=cpu)
    flipped = retrieval_metrics(flipped_model, identities, to_tensor, device=cpu, flip=True)

    assert plain["flip"] is False and flipped["flip"] is True
    assert flipped_model.calls == 2 * plain_model.calls     # each crop and its mirror
    # Mean colour does not change under a mirror, so neither may the scores.
    assert flipped["rank1"] == plain["rank1"] == 1.0
    assert flipped["mAP"] == pytest.approx(plain["mAP"])


def test_batch_contrastive_loss_is_zero_when_separated_and_positive_otherwise():
    from mot.reid.siamese import BatchContrastiveLoss

    loss = BatchContrastiveLoss(margin=1.0)
    labels = torch.tensor([0, 0, 1, 1])
    perfect = F.normalize(torch.tensor([[1.0, 0], [1, 0], [-1, 0], [-1, 0]]), dim=1)
    collapsed = F.normalize(torch.ones(4, 2), dim=1)
    assert float(loss(perfect, labels)) < 1e-6
    assert float(loss(collapsed, labels)) > 0.4       # all negatives at distance 0


def test_identity_batches_are_single_scene_and_worker_independent(tmp_path):
    from mot.data.datasets import ReIDIdentityBatches

    identities, groups = {}, {}
    for identity in range(8):
        for k in range(3):
            path = tmp_path / f"{identity}_{k}.png"
            Image.new("RGB", (8, 16), (identity * 30, 0, 0)).save(path)
            identities.setdefault(identity, []).append(path)
        groups[identity] = "A" if identity < 4 else "B"
    data = ReIDIdentityBatches(identities, groups, to_tensor, batches=6, people=3,
                               crops_per_person=2, seed=1)
    for index in range(6):
        crops, labels = data[index]
        assert crops.shape[0] == 6 and len(set(labels.tolist())) == 3
        assert len({groups[i] for i in labels.tolist()}) == 1
        again, _ = data[index]
        assert torch.equal(crops, again)                 # a function of the index alone
