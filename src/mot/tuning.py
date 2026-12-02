"""Choosing the tracker's parameters from a grid search, and checking that choice.

``scripts/tune_tracker.py`` scores every configuration of a parameter grid on
the held-out sequences and keeps one. The rule is deliberately conservative:
with three sequences, IDF1 differences of a few thousandths are noise, so
every configuration that close to the best counts as tied, and among those
the one that lets the fewest tracks pass between people wins. A shared track
is the failure a viewer of the single-target video actually sees.

Choosing on the same sequences that are then reported flatters the result:
the winner is partly the configuration that happened to suit those three
videos. :func:`cross_validate` measures by how much, by leaving each sequence
out in turn, choosing on the other two, and scoring that choice on the one
left out. Nothing is re-tracked; the grid search already holds every
configuration's score on every sequence.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

#: IDF1 within this of the best is treated as a tie.
TOLERANCE = 0.005

#: Per-sequence rates, averaged over sequences in a summary.
MEAN_METRICS = ("idf1", "mota", "median_coverage")
#: Per-sequence counts, summed over sequences in a summary.
SUM_METRICS = ("over_95", "people", "impure", "long_tracks",
               "links_correct", "links_wrong", "links_unknown")
#: What a fold reports about its chosen configuration on the left-out sequence.
HELD_OUT_METRICS = ("idf1", "mota", "idsw", "impure", "long_tracks", "links_correct",
                    "links_wrong", "links_unknown", "median_coverage", "over_95", "people")


def _params(row: dict, grid_keys: Sequence[str]) -> tuple:
    return tuple(row[k] for k in grid_keys)


def sequences_in(rows: Iterable[dict]) -> list[str]:
    """The sequences the rows cover, in order of first appearance."""
    return list(dict.fromkeys(row["sequence"] for row in rows))


def summarise(
    rows: list[dict], grid_keys: Iterable[str], sequences: Iterable[str] | None = None
) -> list[dict]:
    """One summary per configuration over ``sequences``, best mean IDF1 first.

    Rates (IDF1, MOTA, median coverage) are averaged over sequences, so each
    video counts equally however many people it has; counts are summed.
    Configurations keep the order of their first row, which is the grid's
    order, so the stable sort leaves exact IDF1 ties in grid order -- the
    order ``scripts/tune_tracker.py`` has always used.

    Raises ``ValueError`` unless every configuration has exactly one row for
    each requested sequence: a mean over a subset would favour whichever
    configuration skipped its hardest video.
    """
    keys = list(grid_keys)
    wanted = sequences_in(rows) if sequences is None else list(dict.fromkeys(sequences))
    if not wanted:
        raise ValueError("no sequences to summarise over")
    wanted_set = set(wanted)
    # Every configuration in the rows, so one with no rows on the requested
    # sequences is reported rather than silently dropped.
    by_config: dict[tuple, list[dict]] = {_params(row, keys): [] for row in rows}
    if not by_config:
        raise ValueError("no rows to summarise")
    for row in rows:
        if row["sequence"] in wanted_set:
            by_config[_params(row, keys)].append(row)

    summary = []
    for params, mine in by_config.items():
        seen = sorted(r["sequence"] for r in mine)
        if seen != sorted(wanted):
            raise ValueError(f"configuration {dict(zip(keys, params, strict=True))} has rows "
                             f"for {seen}; expected one for each of {sorted(wanted)}")
        summary.append({**dict(zip(keys, params, strict=True)),
                        **{m: float(np.mean([r[m] for r in mine])) for m in MEAN_METRICS},
                        **{m: int(sum(r[m] for r in mine)) for m in SUM_METRICS}})
    summary.sort(key=lambda s: -s["idf1"])
    return summary


def select(summary: list[dict], tolerance: float = TOLERANCE) -> tuple[dict, int]:
    """The chosen summary and how many configurations tied for best.

    Every configuration within ``tolerance`` of the best mean IDF1 is a
    candidate; the one with the fewest impure tracks wins, then the higher
    IDF1, then the earlier in ``summary``.
    """
    if not summary:
        raise ValueError("no configurations to select from")
    if tolerance < 0:
        raise ValueError(f"tolerance must be non-negative, got {tolerance}")
    if any(not np.isfinite(s["idf1"]) for s in summary):
        raise ValueError("a configuration has a non-finite IDF1")
    best = max(s["idf1"] for s in summary)
    near_best = [s for s in summary if s["idf1"] >= best - tolerance]
    chosen = min(near_best, key=lambda s: (s["impure"], -s["idf1"]))
    return chosen, len(near_best)


def _aggregate(prefix: str, scores: list[dict]) -> dict:
    """Totals over one score per sequence, comparable with a summary's."""
    return {
        f"{prefix}mean_idf1": float(np.mean([s["idf1"] for s in scores])),
        f"{prefix}mean_mota": float(np.mean([s["mota"] for s in scores])),
        f"{prefix}total_idsw": int(sum(s["idsw"] for s in scores)),
        f"{prefix}total_impure": int(sum(s["impure"] for s in scores)),
        f"{prefix}total_long_tracks": int(sum(s["long_tracks"] for s in scores)),
        f"{prefix}links_correct": int(sum(s["links_correct"] for s in scores)),
        f"{prefix}links_wrong": int(sum(s["links_wrong"] for s in scores)),
    }


def cross_validate(
    rows: list[dict], grid_keys: Iterable[str], tolerance: float = TOLERANCE
) -> dict:
    """Leave-one-sequence-out estimate of the selected configuration's quality.

    For each sequence, :func:`select` chooses on the other sequences only,
    and the choice is scored on the one left out. The in-sample choice --
    selected on every sequence, as the final configuration was -- is scored
    the same way, so ``aggregate`` compares like with like: the gap between
    ``in_sample_mean_idf1`` and ``cv_mean_idf1`` is what choosing on the
    reporting set added.

    Each fold also records where its choice ranks by IDF1 among all
    configurations on the left-out sequence, and the best IDF1 any of them
    reached there, which no selection rule could know in advance.
    """
    keys = list(grid_keys)
    sequences = sequences_in(rows)
    if len(sequences) < 2:
        raise ValueError(f"cross-validation needs at least two sequences, got {sequences}")
    everything = summarise(rows, keys, sequences)  # also checks every row is present
    lookup = {(r["sequence"], _params(r, keys)): r for r in rows}

    def scored(params: tuple, sequence: str) -> dict:
        row = lookup[(sequence, params)]
        return {m: row[m] for m in HELD_OUT_METRICS}

    in_sample, in_sample_near = select(everything, tolerance)
    in_params = _params(in_sample, keys)
    in_sample_scores = {seq: scored(in_params, seq) for seq in sequences}

    folds = []
    for held_out in sequences:
        tuned_on = [s for s in sequences if s != held_out]
        chosen, near_best = select(summarise(rows, keys, tuned_on), tolerance)
        params = _params(chosen, keys)
        metrics = scored(params, held_out)
        others = [r["idf1"] for r in rows if r["sequence"] == held_out]
        folds.append({
            "held_out": held_out,
            "tuned_on": tuned_on,
            "chosen": dict(zip(keys, params, strict=True)),
            "near_best": near_best,
            "tuned_on_idf1": chosen["idf1"],
            "same_as_in_sample": params == in_params,
            "held_out_metrics": metrics,
            "held_out_rank": 1 + int(sum(v > metrics["idf1"] for v in others)),
            "held_out_best_idf1": float(max(others)),
        })

    return {
        "tolerance": tolerance,
        "sequences": sequences,
        "configurations": len(everything),
        "in_sample": {
            "chosen": dict(zip(keys, in_params, strict=True)),
            "near_best": in_sample_near,
            "per_sequence": in_sample_scores,
        },
        "folds": folds,
        "aggregate": {
            **_aggregate("cv_", [f["held_out_metrics"] for f in folds]),
            **_aggregate("in_sample_", [in_sample_scores[s] for s in sequences]),
        },
    }
