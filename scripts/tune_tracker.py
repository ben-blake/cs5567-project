#!/usr/bin/env python3
"""Grid-search the tracker's free parameters on the held-out sequences.

    python scripts/tune_tracker.py --detector finetuned --reid-checkpoint ckpt.pt

Every configuration is scored on MOT16-02, 09 and 11 (never trained on) and
ranked by mean IDF1, the measure of how long each person keeps one identity.
The final configuration is the one with the fewest tracks shared between
people among those within 0.005 of the best IDF1.
The whole grid is written to ``outputs/eval/tune_<detector>_<reid>.json`` so
the choice can be audited. Test sequences are never touched.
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
from mot.experiment import run_tracker  # noqa: E402
from mot.splits import VALIDATION  # noqa: E402
from mot.track.offline import StitchConfig  # noqa: E402
from mot.track.tracker import FINAL_CONFIG  # noqa: E402

GRID = {
    "low_score_threshold": [0.7, 0.5],                # 0.7 = no second pass
    "iou_threshold": [0.3, 0.5, 0.6],                  # overlap needed for an online match
    "max_age": [30, 10, 5],                            # frames a lost track stays matchable
    "online_appearance_gate": [0.6, 0.3, 0.2, 0.15],   # cosine distance vetoing a match
    "stitch_distance": [0.0, 0.15, 0.25, 0.35],        # 0 = no stitching
}
MAX_INTERPOLATION_GAP = 40
MIN_LENGTH = 15

_CACHE: dict = {}


def _load(detector: str, reid: str, seq: str):
    key = (detector, reid, seq)
    if key not in _CACHE:
        sequence = resolve_sequence(seq)
        dets = SequenceDetections.load(PATHS.outputs / "detections" / detector / f"{seq}.npz")
        emb = np.load(PATHS.outputs / "embeddings" / f"{detector}_{reid}" / f"{seq}.npy")
        _CACHE[key] = (sequence, dets, emb)
    return _CACHE[key]


def score(job):
    detector, reid, seq, params = job
    sequence, dets, emb = _load(detector, reid, seq)
    frames = list(range(1, sequence.info.seq_length + 1))
    kwargs = {**FINAL_CONFIG, "low_score_threshold": params["low_score_threshold"],
              "iou_threshold": params["iou_threshold"], "max_age": params["max_age"],
              "max_appearance_distance": params["online_appearance_gate"]}
    run = run_tracker(
        dets, frames, emb, kwargs, offline=True,
        max_interpolation_gap=MAX_INTERPOLATION_GAP,
        min_length=MIN_LENGTH,
        enable_stitch=params["stitch_distance"] > 0,
        stitch_config=StitchConfig(max_appearance_distance=params["stitch_distance"]),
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
    args = parser.parse_args()

    reid = args.reid_checkpoint.stem
    combos = [dict(zip(GRID, values, strict=True)) for values in itertools.product(*GRID.values())]
    jobs = [(args.detector, reid, seq, c) for c in combos for seq in VALIDATION]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score, jobs, chunksize=4))

    summary = []
    for c in combos:
        mine = [r for r in rows if all(r[k] == v for k, v in c.items())]
        summary.append({**c, **{m: float(np.mean([r[m] for r in mine]))
                                for m in ("idf1", "mota", "median_coverage")},
                        **{m: int(sum(r[m] for r in mine))
                           for m in ("over_95", "people", "impure", "long_tracks",
                                     "links_correct", "links_wrong", "links_unknown")}})
    summary.sort(key=lambda s: -s["idf1"])
    near_best = [s for s in summary if s["idf1"] >= summary[0]["idf1"] - 0.005]
    chosen = min(near_best, key=lambda s: (s["impure"], -s["idf1"]))
    print(f"{len(near_best)} configurations within 0.005 of the best IDF1; chosen:")
    print({k: chosen[k] for k in [*GRID, "idf1", "mota", "impure", "long_tracks",
                                  "links_correct", "links_wrong", "links_unknown"]})
    for s in summary[:18]:
        print(f"low {s['low_score_threshold']} iou {s['iou_threshold']} age {s['max_age']:2d} "
              f"gate {s['online_appearance_gate']} stitch {s['stitch_distance']:.2f} "
              f"| IDF1 {s['idf1']:.4f} MOTA {s['mota']:.4f} "
              f"medcov {s['median_coverage']:.3f} >=95% {s['over_95']} "
              f"impure {s['impure']}/{s['long_tracks']} "
              f"links ok/wrong/unk {s['links_correct']}/{s['links_wrong']}/{s['links_unknown']}")

    out = PATHS.outputs / "eval" / f"tune_{args.detector}_{reid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"grid": GRID, "chosen": chosen, "near_best": len(near_best),
                               "summary": summary, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
