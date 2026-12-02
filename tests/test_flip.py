"""Mirror-image test-time augmentation for Re-ID embeddings.

Flipping must make the embedding blind to left/right, keep it unit norm, and
leave the default path exactly as it was: every cached embedding and reported
number was produced without it.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from mot.experiment import embed_detections, run_name
from mot.pipeline import crop_people
from mot.reid.siamese import CROP_SIZE, SiameseNetwork, embed_crops

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return SiameseNetwork(backbone="small", pretrained=False).eval()


@pytest.fixture(scope="module")
def crops():
    torch.manual_seed(1)
    return torch.rand(6, 3, *CROP_SIZE)


def mirror(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, dims=[3])


def test_flipped_embedding_ignores_left_and_right(model, crops):
    plain, plain_mirrored = embed_crops(model, crops), embed_crops(model, mirror(crops))
    # Without flipping the network does see a difference, so the check below
    # is not passing by accident.
    assert not torch.allclose(plain, plain_mirrored, atol=1e-4)

    flipped = embed_crops(model, crops, flip=True)
    assert torch.allclose(flipped, embed_crops(model, mirror(crops), flip=True), atol=1e-6)


def test_flipped_embeddings_are_unit_norm(model, crops):
    norms = embed_crops(model, crops, flip=True).norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_flip_is_the_renormalised_sum_of_both_views(model, crops):
    with torch.no_grad():
        expected = F.normalize(model.forward_once(crops) + model.forward_once(mirror(crops)),
                               dim=1)
    assert torch.allclose(embed_crops(model, crops, flip=True), expected, atol=1e-6)


def test_default_is_unchanged(model, crops):
    with torch.no_grad():
        expected = model.forward_once(crops)
    assert torch.equal(embed_crops(model, crops), expected)
    assert torch.equal(embed_crops(model, crops, flip=False), expected)


def test_flip_does_not_depend_on_batching(model, crops):
    whole = embed_crops(model, crops, flip=True)
    pieces = embed_crops(model, crops, flip=True, batch_size=4)    # 4 + 2
    assert torch.allclose(whole, pieces, atol=1e-6)


def test_no_crops_gives_an_empty_embedding(model):
    empty = embed_crops(model, torch.empty(0, 3, *CROP_SIZE), flip=True)
    assert empty.shape == (0, model.embedding_dim)


def test_embed_detections_passes_flip_through(model, tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "000001.jpg"
    Image.fromarray(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)).save(path)
    sequence = SimpleNamespace(name="MOT16-XX", frame_path=lambda frame: path)
    boxes = np.array([[10, 5, 50, 100], [60, 10, 110, 115], [120, 0, 150, 60]],
                     dtype=np.float32)
    detections = SimpleNamespace(frames=np.ones(3, dtype=int), boxes=boxes,
                                 scores=np.array([0.9, 0.8, 0.1], dtype=np.float32))

    got = embed_detections(model, sequence, detections, min_score=0.3, progress=False,
                           flip=True)
    crops = crop_people(Image.open(path).convert("RGB"), boxes[:2])
    assert np.allclose(got[:2], embed_crops(model, crops, flip=True).numpy(), atol=1e-6)
    assert not got[2].any()                                  # below the floor: never read

    plain = embed_detections(model, sequence, detections, min_score=0.3, progress=False)
    assert np.array_equal(plain[:2], embed_crops(model, crops).numpy())
    assert not np.allclose(plain[:2], got[:2], atol=1e-4)


def test_flipped_embeddings_get_their_own_name():
    assert run_name("finetuned", "reid_resnet18") == "finetuned_reid_resnet18"
    assert run_name("finetuned", "reid_resnet18", flip=False) == "finetuned_reid_resnet18"
    assert run_name("finetuned", "reid_resnet18", flip=True) == "finetuned_reid_resnet18_flip"


@pytest.mark.parametrize(
    "script", ["evaluate_tracking.py", "final_video.py", "eval_reid.py", "benchmark_speed.py"])
def test_scripts_offer_flip(script, monkeypatch, capsys):
    # Run each script's own argument parser; --help exits before any data or
    # checkpoint is touched. sys.path is restored because scripts extend it.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", [script, "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPTS / script), run_name="__main__")
    assert exit_info.value.code == 0
    assert "--flip" in capsys.readouterr().out
