"""Rank-1 / mAP must not be inflated by near-duplicate crops."""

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
