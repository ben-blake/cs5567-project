#!/usr/bin/env python3
"""Cross-validate the tracker's parameter choice across the held-out sequences.

    python scripts/cross_validate_tuning.py
    python scripts/cross_validate_tuning.py --tune outputs/eval/tune_<detector>_<reid>.json

``scripts/tune_tracker.py`` chose the final configuration on MOT16-02, 09 and
11, the same sequences the results are reported on, so those results are
in-sample. This applies the same selection rule once per sequence, choosing
on the other two and scoring the choice on the one left out, and sets the
cross-validated numbers beside the in-sample ones. It reads the grid search's
JSON, which holds every configuration's score on every sequence, so nothing
is re-tracked and no dataset is needed. Writes ``cv_<input name>`` next to
the input unless ``--out`` says otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mot.tuning import TOLERANCE, cross_validate  # noqa: E402

DEFAULT_TUNE = (ROOT / "report" / "data" / "outputs" / "eval"
                / "tune_finetuned_reid_resnet18_hard_market_batch.json")

#: Short labels for the grid's parameters, as ``scripts/tune_tracker.py`` prints them.
LABELS = {"low_score_threshold": "low", "iou_threshold": "iou", "max_age": "age",
          "online_appearance_gate": "gate", "stitch_distance": "stitch"}


def describe(params: dict) -> str:
    return " ".join(f"{LABELS.get(k, k)} {v}" for k, v in params.items())


def report(result: dict) -> None:
    """Print the folds, then the in-sample and cross-validated totals side by side."""
    sequences = result["sequences"]
    print(f"leave-one-sequence-out over {', '.join(sequences)}: "
          f"{result['configurations']} configurations, IDF1 tolerance {result['tolerance']}")
    print(f"in-sample choice (all {len(sequences)} sequences, "
          f"{result['in_sample']['near_best']} near best): "
          f"{describe(result['in_sample']['chosen'])}\n")

    for fold in result["folds"]:
        held_out, m = fold["held_out"], fold["held_out_metrics"]
        same = " (same as in-sample)" if fold["same_as_in_sample"] else ""
        print(f"{held_out} held out; chosen on {' + '.join(fold['tuned_on'])} "
              f"({fold['near_best']} near best, IDF1 there {fold['tuned_on_idf1']:.4f}):")
        print(f"  {describe(fold['chosen'])}{same}")
        print(f"  on {held_out}: IDF1 {m['idf1']:.4f} (in-sample choice "
              f"{result['in_sample']['per_sequence'][held_out]['idf1']:.4f}, best of grid "
              f"{fold['held_out_best_idf1']:.4f}, rank {fold['held_out_rank']}/"
              f"{result['configurations']}) MOTA {m['mota']:.4f} IDSW {m['idsw']} "
              f"impure {m['impure']}/{m['long_tracks']} "
              f"links ok/wrong/unk {m['links_correct']}/{m['links_wrong']}/{m['links_unknown']}")

    a = result["aggregate"]
    rows = [
        ("mean IDF1", f"{a['in_sample_mean_idf1']:.4f}", f"{a['cv_mean_idf1']:.4f}",
         f"{a['cv_mean_idf1'] - a['in_sample_mean_idf1']:+.4f}"),
        ("mean MOTA", f"{a['in_sample_mean_mota']:.4f}", f"{a['cv_mean_mota']:.4f}",
         f"{a['cv_mean_mota'] - a['in_sample_mean_mota']:+.4f}"),
        ("ID switches", str(a["in_sample_total_idsw"]), str(a["cv_total_idsw"]),
         f"{a['cv_total_idsw'] - a['in_sample_total_idsw']:+d}"),
        ("impure / long tracks",
         f"{a['in_sample_total_impure']}/{a['in_sample_total_long_tracks']}",
         f"{a['cv_total_impure']}/{a['cv_total_long_tracks']}",
         f"{a['cv_total_impure'] - a['in_sample_total_impure']:+d}"),
        ("links correct / wrong",
         f"{a['in_sample_links_correct']}/{a['in_sample_links_wrong']}",
         f"{a['cv_links_correct']}/{a['cv_links_wrong']}", ""),
    ]
    print(f"\n{'':22s} {'in-sample':>10s} {'cross-val':>10s} {'change':>8s}")
    for name, inside, cv, change in rows:
        print(f"{name:22s} {inside:>10s} {cv:>10s} {change:>8s}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", type=Path, default=DEFAULT_TUNE,
                        help="JSON written by scripts/tune_tracker.py")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: cv_<input name> in the input's folder")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE,
                        help="IDF1 margin within which configurations count as tied")
    args = parser.parse_args()

    data = json.loads(args.tune.read_text())
    result = cross_validate(data["rows"], list(data["grid"]), tolerance=args.tolerance)
    result["source"] = args.tune.name
    report(result)

    out = args.out or args.tune.with_name(f"cv_{args.tune.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
