#!/usr/bin/env python3
"""Grid-search the tracker's free parameters on the held-out sequences.

    python scripts/tune_tracker.py --detector finetuned --reid-checkpoint ckpt.pt

Every configuration is scored on MOT16-02, 09 and 11 (never trained on) and
ranked by mean IDF1, the measure of how long each person keeps one identity.
The final configuration is the one with the fewest tracks shared between
people among those within 0.005 of the best IDF1 (``mot.tuning``).
The whole grid is written to ``outputs/eval/tune_<detector>_<reid>.json`` so
the choice can be audited. Test sequences are never touched.
``scripts/cross_validate_tuning.py`` reads that file to measure how much
choosing on the sequences that are also reported flatters the result.

``--stage stitch`` keeps the shipped online settings and searches only the
stitching safeguards (``STITCH_GRID``); ``--flip`` uses embeddings computed
with flip test-time augmentation. Both write to their own output file.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS  # noqa: E402
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.cache import SequenceDetections  # noqa: E402
from mot.eval.benchmark import evaluate, link_precision  # noqa: E402
from mot.experiment import run_name, run_tracker  # noqa: E402
from mot.splits import VALIDATION  # noqa: E402
from mot.track.offline import StitchConfig  # noqa: E402
from mot.track.tracker import FINAL_CONFIG  # noqa: E402
from mot.tuning import TOLERANCE, select, summarise  # noqa: E402

GRID = {
    "low_score_threshold": [0.7, 0.5],                # 0.7 = no second pass
    "iou_threshold": [0.3, 0.5, 0.6],                  # overlap needed for an online match
    "max_age": [30, 10, 5],                            # frames a lost track stays matchable
    "online_appearance_gate": [0.6, 0.3, 0.2, 0.15],   # cosine distance vetoing a match
    "stitch_distance": [0.0, 0.15, 0.25, 0.35],        # 0 = no stitching
}
#: Stitching safeguards, searched with the online settings fixed at
#: FINAL_CONFIG. Includes the shipped setting (0.25, 0.0, greedy).
STITCH_GRID = {
    "stitch_distance": [0.15, 0.2, 0.25, 0.3, 0.35],
    "ambiguity_margin": [0.0, 0.02, 0.05, 0.1],
    "assignment": ["greedy", "hungarian"],
}
MAX_INTERPOLATION_GAP = 40
MIN_LENGTH = 15

_CACHE: dict = {}


def _load(detector: str, reid: str, seq: str, flip: bool = False):
    key = (detector, reid, seq, flip)
    if key not in _CACHE:
        sequence = resolve_sequence(seq)
        dets = SequenceDetections.load(PATHS.outputs / "detections" / detector / f"{seq}.npz")
        emb = np.load(PATHS.outputs / "embeddings" / run_name(detector, reid, flip)
                      / f"{seq}.npy")
        _CACHE[key] = (sequence, dets, emb)
    return _CACHE[key]


def score(job):
    detector, reid, seq, params, *rest = job
    flip = bool(rest[0]) if rest else False
    sequence, dets, emb = _load(detector, reid, seq, flip)
    frames = list(range(1, sequence.info.seq_length + 1))
    # Parameters absent from the grid take their shipped values.
    kwargs = {**FINAL_CONFIG,
              "low_score_threshold": params.get("low_score_threshold",
                                                FINAL_CONFIG["low_score_threshold"]),
              "iou_threshold": params.get("iou_threshold", FINAL_CONFIG["iou_threshold"]),
              "max_age": params.get("max_age", FINAL_CONFIG["max_age"]),
              "max_appearance_distance": params.get(
                  "online_appearance_gate", FINAL_CONFIG["max_appearance_distance"])}
    run = run_tracker(
        dets, frames, emb, kwargs, offline=True,
        max_interpolation_gap=MAX_INTERPOLATION_GAP,
        min_length=MIN_LENGTH,
        enable_stitch=params["stitch_distance"] > 0,
        stitch_config=StitchConfig(
            max_appearance_distance=params["stitch_distance"],
            ambiguity_margin=params.get("ambiguity_margin", 0.0),
            assignment=params.get("assignment", "greedy"),
        ),
    )
    report = evaluate(sequence, run.predictions(), frames)
    long = [t for t in report.targets if t.gt_frames >= 100]
    return {
        "sequence": seq, **params,
        "idf1": report.idf1, "mota": report.mota, "idsw": report.id_switches,
        "fp": report.false_positives, "fn": report.misses,
        "median_coverage": float(np.median([t.coverage for t in long])) if long else 0.0,
        "over_95": int(sum(t.coverage >= 0.95 for t in long)), "people": len(long),
        "impure": report.impure_tracks, "long_tracks": report.long_tracks,
        **{f"links_{k}": v for k, v in link_precision(sequence, run.tracklets, run.links).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="finetuned")
    parser.add_argument("--reid-checkpoint", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage", choices=["tracker", "stitch"], default="tracker",
                        help="tracker: the full grid; stitch: safeguards, online fixed")
    parser.add_argument("--flip", action="store_true",
                        help="use embeddings computed with flip test-time augmentation")
    args = parser.parse_args()

    reid = args.reid_checkpoint.stem
    grid = GRID if args.stage == "tracker" else STITCH_GRID
    combos = [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]
    jobs = [(args.detector, reid, seq, c, args.flip) for c in combos for seq in VALIDATION]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score, jobs, chunksize=4))

    summary = summarise(rows, grid, VALIDATION)
    chosen, near_best = select(summary, TOLERANCE)
    print(f"{near_best} configurations within {TOLERANCE} of the best IDF1; chosen:")
    print({k: chosen[k] for k in [*grid, "idf1", "mota", "impure", "long_tracks",
                                  "links_correct", "links_wrong", "links_unknown"]})
    for s in summary[:18]:
        label = " ".join(f"{k} {s[k]}" for k in grid)
        print(f"{label} | IDF1 {s['idf1']:.4f} MOTA {s['mota']:.4f} "
              f"medcov {s['median_coverage']:.3f} >=95% {s['over_95']} "
              f"impure {s['impure']}/{s['long_tracks']} "
              f"links ok/wrong/unk {s['links_correct']}/{s['links_wrong']}/{s['links_unknown']}")

    stage = "" if args.stage == "tracker" else "stitch_"
    out = PATHS.outputs / "eval" / f"tune_{stage}{run_name(args.detector, reid, args.flip)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"grid": grid, "chosen": chosen, "near_best": near_best,
                               "summary": summary, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
