"""Interpolated boxes scored against ground truth, on a hand-built sequence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mot.data.mot16 import Sequence
from mot.detect.cache import SequenceDetections
from mot.eval.benchmark import (
    InterpolationEvidence,
    interpolation_accuracy,
    interpolation_evidence,
)
from mot.track.offline import TrackRow

ROOT = Path(__file__).resolve().parents[1]

# xyxy, 0-indexed. The gt file below is 1-indexed, so left/top are one more.
PERSON_1 = np.array([0, 0, 100, 200], dtype=np.float32)
PERSON_2 = np.array([500, 0, 600, 200], dtype=np.float32)
STATIC = np.array([1000, 500, 1050, 600], dtype=np.float32)   # a class-7 distractor


def gt_line(frame, person, box, conf=1, cls=1, visibility=1.0):
    x1, y1, x2, y2 = (float(v) for v in box)
    return f"{frame},{person},{x1 + 1},{y1 + 1},{x2 - x1},{y2 - y1},{conf},{cls},{visibility}"


def make_sequence(root: Path, lines: list[str], length: int) -> Sequence:
    root.mkdir(parents=True)
    (root / "seqinfo.ini").write_text(textwrap.dedent(f"""\
        [Sequence]
        name={root.name}
        imDir=img1
        frameRate=30
        seqLength={length}
        imWidth=1920
        imHeight=1080
        imExt=.jpg
        """))
    (root / "gt").mkdir()
    (root / "gt" / "gt.txt").write_text("\n".join(lines) + "\n")
    return Sequence(root)


@pytest.fixture
def sequence(tmp_path):
    occluded = {4: 0.2, 5: 0.3, 6: 0.4}
    lines = []
    for f in range(1, 11):
        # Frame 8: person 1 is annotated but not scored (confidence 0).
        lines.append(gt_line(f, 1, PERSON_1, conf=0 if f == 8 else 1,
                             visibility=occluded.get(f, 1.0)))
        lines.append(gt_line(f, 2, PERSON_2))
        lines.append(gt_line(f, 9, STATIC, cls=7))
    return make_sequence(tmp_path / "SYN-01", lines, length=10)


def shifted(box, dx):
    return box + np.array([dx, 0, dx, 0], dtype=np.float32)


def row(frame, track, box, interpolated=False):
    return TrackRow(frame, track, np.asarray(box, dtype=np.float32), 0.0 if interpolated else 0.9,
                    interpolated)


@pytest.fixture
def rows():
    return [
        # Track 1 follows person 1: four of its five detections are on them.
        *(row(f, 1, PERSON_1) for f in (1, 2, 3)),
        row(4, 1, PERSON_1, interpolated=True),               # on target: IoU 1
        row(5, 1, shifted(PERSON_1, 50), interpolated=True),  # half off: IoU 1/3
        row(6, 1, PERSON_2, interpolated=True),               # on someone else: IoU 0
        row(7, 1, PERSON_2),                                  # one detection on person 2
        row(8, 1, PERSON_1, interpolated=True),               # person 1 not scored here
        *(row(f, 1, PERSON_1) for f in (9, 10)),
        # Track 2 sits on a distractor, which the benchmark does not score.
        *(row(f, 2, STATIC) for f in (1, 2, 4)),
        row(3, 2, STATIC, interpolated=True),
        # Track 3 follows person 2 with no gaps: no part of the reference.
        *(row(f, 3, PERSON_2) for f in (1, 2, 3)),
    ]


def test_scores_every_interpolated_row(sequence, rows):
    result = interpolation_accuracy(sequence, rows, list(range(1, 11)))
    assert result["interpolated"] == 5
    assert result["judged"] == 3
    assert result["hits"] == 1
    assert result["hit_rate"] == 1 / 3
    assert result["mean_iou"] == pytest.approx(4 / 9)
    assert result["median_iou"] == pytest.approx(1 / 3)
    # Visibility of person 1 in the three judged frames.
    assert result["mean_visibility"] == pytest.approx(0.3)
    assert result["no_person"] == 1
    assert result["person_absent"] == 1
    assert result["judged"] + result["no_person"] + result["person_absent"] == 5
    # Detected rows of track 1 against person 1: frames 1-3, 7, 9, 10; frame 7 misses.
    assert result["detected_judged"] == 6
    assert result["detected_hit_rate"] == 5 / 6
    assert result["detected_mean_iou"] == pytest.approx(5 / 6)


def test_only_rows_in_the_given_frames_count(sequence, rows):
    result = interpolation_accuracy(sequence, rows, [1, 2, 3, 4, 5])
    assert (result["interpolated"], result["judged"], result["hits"]) == (3, 2, 1)
    assert result["hit_rate"] == 0.5
    assert (result["no_person"], result["person_absent"]) == (1, 0)
    assert (result["detected_judged"], result["detected_hit_rate"]) == (3, 1.0)


def test_pooling_weights_rows_not_sequences(sequence, rows):
    full = interpolation_evidence(sequence, rows, list(range(1, 11)))
    part = interpolation_evidence(sequence, rows, [1, 2, 3, 4, 5])
    pooled = InterpolationEvidence.pooled([full, part]).summary()
    assert (pooled["interpolated"], pooled["judged"], pooled["hits"]) == (8, 5, 2)
    # 2 of 5 rows, not the mean of 1/3 and 1/2.
    assert pooled["hit_rate"] == 0.4
    assert (pooled["no_person"], pooled["person_absent"]) == (2, 1)
    assert pooled["detected_judged"] == 9
    assert pooled["detected_hit_rate"] == 8 / 9


def test_nothing_to_judge_is_not_a_zero(sequence):
    detected_only = [row(f, 1, PERSON_1) for f in range(1, 11)]
    result = interpolation_accuracy(sequence, detected_only, list(range(1, 11)))
    assert (result["interpolated"], result["judged"], result["detected_judged"]) == (0, 0, 0)
    for key in ("hit_rate", "mean_iou", "median_iou", "mean_visibility",
                "detected_hit_rate", "detected_mean_iou"):
        assert result[key] is None


# ----------------------------------------------------------------------------- script


def walking(frame):
    x = 100.0 + 4.0 * frame
    return np.array([x, 100, x + 50, 250], dtype=np.float32)


@pytest.fixture
def cached(tmp_path):
    """One person walking for 40 frames, missed by the detector in 16-18."""
    gap = (16, 17, 18)
    sequence = make_sequence(
        tmp_path / "SYN-02",
        [gt_line(f, 1, walking(f), visibility=0.1 if f in gap else 1.0) for f in range(1, 41)],
        length=40,
    )
    frames = np.array([f for f in range(1, 41) if f not in gap], dtype=np.int32)
    out = tmp_path / "out"
    SequenceDetections(
        sequence=sequence.name, frames=frames, boxes=np.stack([walking(f) for f in frames]),
        scores=np.full(len(frames), 0.9, np.float32),
    ).save(out / "detections" / "finetuned" / f"{sequence.name}.npz")
    embeddings = np.tile(np.eye(4, dtype=np.float32)[0], (len(frames), 1))
    (out / "embeddings" / "finetuned_reid_test").mkdir(parents=True)
    np.save(out / "embeddings" / "finetuned_reid_test" / f"{sequence.name}.npy", embeddings)
    return sequence, out


def run_script(sequence, out, *extra):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "interpolation_accuracy.py"),
         "--reid-checkpoint", "checkpoints/reid_test.pt", "--sequences", str(sequence.root),
         *extra],
        env={**os.environ, "MOT_OUT": str(out)}, capture_output=True, text=True,
    )


def test_script_scores_the_final_tracker(cached):
    sequence, out = cached
    done = run_script(sequence, out)
    assert done.returncode == 0, done.stderr
    result = json.loads((out / "eval" / "interpolation_finetuned_reid_test.json").read_text())
    assert (result["detector"], result["reid"], result["flip"]) == ("finetuned", "reid_test",
                                                                     False)
    per_sequence = result["sequences"][sequence.name]
    # The gap is linear motion, so the straight-line estimate is exact.
    assert (per_sequence["interpolated"], per_sequence["judged"], per_sequence["hits"]) == (3, 3, 3)
    assert per_sequence["mean_visibility"] == pytest.approx(0.1)
    assert per_sequence["detected_judged"] == 37
    assert result["pooled"] == per_sequence


def test_script_explains_missing_embeddings(cached):
    sequence, out = cached
    done = run_script(sequence, out, "--flip")   # only unflipped embeddings are cached
    assert done.returncode != 0
    assert "finetuned_reid_test_flip" in done.stderr
    assert "scripts/evaluate_tracking.py" in done.stderr
    assert not (out / "eval").exists()


def test_interpolated_stretch_lengths():
    from types import SimpleNamespace

    from mot.eval.benchmark import _run_lengths

    flags = [False, True, True, False, True, False, True, True, True]
    rows = [SimpleNamespace(frame=f + 1, interpolated=i) for f, i in enumerate(flags)]
    assert _run_lengths(rows) == {2: 2, 3: 2, 5: 1, 7: 3, 8: 3, 9: 3}
