#!/usr/bin/env python3
"""Score tracker configurations on the held-out sequences.

    python scripts/evaluate_tracking.py --detector coco --reid-checkpoint ckpt.pt

Reads cached detections (``scripts/cache_detections.py``), embeds them once
per Re-ID model, then runs each configuration in ``CONFIGS`` -- a ladder
from the midterm tracker to the final one, one change per rung -- and writes
every number to ``outputs/eval/<detector>_<reid>.json``.

``--flip`` embeds each crop together with its mirror image (test-time
augmentation, see ``embed_crops``). Those embeddings are cached, and the
results written, under names ending in ``_flip``, so the two never mix.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.config import PATHS, get_device  # noqa: E402
from mot.data.mot16 import resolve_sequence  # noqa: E402
from mot.detect.cache import SequenceDetections  # noqa: E402
from mot.eval.benchmark import detection_quality, evaluate, link_precision  # noqa: E402
from mot.experiment import FINAL_OFFLINE, embed_detections, run_name, run_tracker  # noqa: E402
from mot.reid.siamese import load_checkpoint  # noqa: E402
from mot.splits import VALIDATION  # noqa: E402
from mot.track.tracker import FINAL_CONFIG  # noqa: E402

MIDTERM = dict(appearance_weight=0.5)
ONLINE = dict(use_scores=False, offline=False)
OFFLINE = dict(offline=True, **FINAL_OFFLINE)

#: name -> (tracker kwargs, run_tracker options). The first six are a ladder,
#: each adding one change; the last two are variants of the final system.
CONFIGS = {
    "midterm (IoU only)": (dict(appearance_weight=0.0), ONLINE),
    "midterm (IoU + Re-ID)": (MIDTERM, ONLINE),
    "+ Kalman motion": ({**MIDTERM, "kalman": True}, ONLINE),
    "+ tight gates": (FINAL_CONFIG, dict(offline=False)),
    "+ interpolation": (FINAL_CONFIG, {**OFFLINE, "enable_stitch": False}),
    "+ Re-ID stitching (final)": (FINAL_CONFIG, OFFLINE),
    "final + low-score pass": ({**FINAL_CONFIG, "low_score_threshold": 0.5}, OFFLINE),
    "final without Re-ID": ({**FINAL_CONFIG, "appearance_weight": 0.0},
                            {**OFFLINE, "enable_stitch": False}),
}


def summarise_targets(report) -> dict:
    long = [t for t in report.targets if t.gt_frames >= 100]
    coverage = [t.coverage for t in long]
    best = report.targets[0] if report.targets else None
    return {
        "people_100plus": len(long),
        "median_coverage": float(np.median(coverage)) if coverage else 0.0,
        "people_over_90": int(sum(c >= 0.9 for c in coverage)),
        "people_over_95": int(sum(c >= 0.95 for c in coverage)),
        "people_perfect_visible": int(
            sum(t.visible_coverage >= 0.999 and t.switches == 0 for t in long)
        ),
        "best": None if best is None else best.__dict__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="coco", help="cache folder name")
    parser.add_argument("--reid-checkpoint", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", default=list(VALIDATION))
    parser.add_argument("--configs", nargs="*", default=None, help="subset of CONFIGS")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--flip", action="store_true",
                        help="embed each crop and its mirror image (test-time augmentation)")
    args = parser.parse_args()

    device = get_device()
    reid = load_checkpoint(args.reid_checkpoint).eval().to(device)
    reid_name = args.reid_checkpoint.stem
    names = args.configs or list(CONFIGS)
    results: dict = {"detector": args.detector, "reid": reid_name, "flip": args.flip,
                     "device": str(device), "sequences": {}}

    for seq_name in args.sequences:
        sequence = resolve_sequence(seq_name)
        detections = SequenceDetections.load(
            PATHS.outputs / "detections" / args.detector / f"{sequence.name}.npz")
        frames = list(range(1, sequence.info.seq_length + 1))

        emb_path = (PATHS.outputs / "embeddings" / run_name(args.detector, reid_name, args.flip)
                    / f"{seq_name}.npy")
        started = time.perf_counter()
        if emb_path.is_file():
            embeddings = np.load(emb_path)
        else:
            embeddings = embed_detections(reid, sequence, detections, min_score=0.3,
                                          device=device, progress=False, flip=args.flip)
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(emb_path, embeddings)
        embed_seconds = time.perf_counter() - started

        by_frame = {}
        for threshold in (0.5, 0.7):
            keep = detections.scores >= threshold
            boxes = {f: detections.boxes[keep & (detections.frames == f)] for f in frames}
            by_frame[str(threshold)] = detection_quality(sequence, boxes, frames)

        entry = {"frames": len(frames), "detection": by_frame,
                 "detector_seconds_per_frame": detections.seconds_per_frame,
                 "embedding_seconds": embed_seconds, "configs": {}}
        for name in names:
            tracker_kwargs, options = CONFIGS[name]
            run = run_tracker(detections, frames, embeddings, tracker_kwargs, **options)
            report = evaluate(sequence, run.predictions(), frames)
            entry["configs"][name] = {
                **report.summary(),
                **summarise_targets(report),
                "tracker_seconds": run.tracker_seconds,
                "links": len(run.links),
                "link_check": link_precision(sequence, run.tracklets, run.links),
                "interpolated_rows": int(sum(r.interpolated for r in run.rows)),
                "rows": len(run.rows),
                "per_person": [
                    [t.gt_id, t.gt_frames, round(t.coverage, 4), round(t.visible_coverage, 4),
                     t.switches, t.pred_ids_used, t.foreign_frames]
                    for t in report.targets
                ],
            }
            c = entry["configs"][name]
            print(f"{seq_name} | {name:28s} MOTA {c['mota']:.3f} IDF1 {c['idf1']:.3f} "
                  f"IDSW {c['id_switches']:4d} rec {c['recall']:.3f} "
                  f"median cov {c['median_coverage']:.3f} >=95% {c['people_over_95']}/"
                  f"{c['people_100plus']} impure {c['impure_tracks']}/{c['long_tracks']} "
                  f"links {c['link_check']}", flush=True)
        results["sequences"][seq_name] = entry

    stem = run_name(args.detector, reid_name, args.flip)
    out = args.out or PATHS.outputs / "eval" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
