"""Tracker parameter selection, and its leave-one-sequence-out check."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mot.splits import VALIDATION
from mot.tuning import cross_validate, select, sequences_in, summarise

ROOT = Path(__file__).resolve().parents[1]
TUNE = (ROOT / "report" / "data" / "outputs" / "eval"
        / "tune_finetuned_reid_resnet18_hard_market_batch.json")
GRID = ("x", "y")


def row(sequence, x, idf1, impure=0, y=0.5, **overrides):
    """One grid-search result, shaped like ``scripts/tune_tracker.py`` writes it."""
    return {"sequence": sequence, "x": x, "y": y, "idf1": idf1, "mota": idf1 - 0.1,
            "idsw": 10 * x, "fp": 0, "fn": 0, "median_coverage": 0.5, "over_95": 1,
            "people": 10, "impure": impure, "long_tracks": 20, "links_correct": x,
            "links_wrong": 1, "links_unknown": 2, **overrides}


def candidate(name, idf1, impure):
    return {"name": name, "idf1": idf1, "impure": impure}


class TestSelect:
    def test_fewer_shared_tracks_beat_a_slightly_higher_idf1(self):
        chosen, near = select([candidate("a", 0.630, 30), candidate("b", 0.627, 23)])
        assert chosen["name"] == "b" and near == 2

    def test_outside_the_tolerance_never_chosen(self):
        chosen, near = select([candidate("a", 0.630, 30), candidate("b", 0.620, 0)])
        assert chosen["name"] == "a" and near == 1

    def test_equal_shared_tracks_prefer_higher_idf1(self):
        chosen, near = select([candidate("a", 0.628, 5), candidate("b", 0.630, 5),
                               candidate("c", 0.629, 5)])
        assert chosen["name"] == "b" and near == 3

    def test_exact_tie_keeps_the_earlier(self):
        chosen, _ = select([candidate("a", 0.63, 5), candidate("b", 0.63, 5)])
        assert chosen["name"] == "a"

    def test_does_not_assume_the_summary_is_sorted(self):
        chosen, near = select([candidate("a", 0.50, 0), candidate("b", 0.70, 9),
                               candidate("c", 0.698, 4)])
        assert chosen["name"] == "c" and near == 2

    def test_tolerance_widens_the_candidates(self):
        summary = [candidate("a", 0.630, 30), candidate("b", 0.620, 0)]
        assert select(summary, tolerance=0.0)[0]["name"] == "a"
        assert select(summary, tolerance=0.02) == (summary[1], 2)

    def test_rejects_empty_summary_and_negative_tolerance(self):
        with pytest.raises(ValueError):
            select([])
        with pytest.raises(ValueError):
            select([candidate("a", 0.6, 0)], tolerance=-0.001)


class TestSummarise:
    def test_means_rates_and_sums_counts_per_configuration(self):
        rows = [row("A", 1, 0.4, impure=2), row("B", 1, 0.6, impure=3),
                row("A", 2, 0.8, impure=1), row("B", 2, 0.9, impure=1)]
        summary = summarise(rows, GRID, ["A", "B"])
        assert [s["x"] for s in summary] == [2, 1]  # best mean IDF1 first
        assert summary[1] == pytest.approx({
            "x": 1, "y": 0.5, "idf1": 0.5, "mota": 0.4, "median_coverage": 0.5,
            "over_95": 2, "people": 20, "impure": 5, "long_tracks": 40,
            "links_correct": 2, "links_wrong": 2, "links_unknown": 4})
        # Same keys, in the order scripts/tune_tracker.py has always written them.
        assert list(summary[1]) == ["x", "y", "idf1", "mota", "median_coverage", "over_95",
                                    "people", "impure", "long_tracks", "links_correct",
                                    "links_wrong", "links_unknown"]

    def test_only_the_requested_sequences_count(self):
        rows = [row("A", 1, 0.4), row("B", 1, 0.6), row("A", 2, 0.8), row("B", 2, 0.1)]
        assert [s["x"] for s in summarise(rows, GRID, ["A"])] == [2, 1]
        assert [s["x"] for s in summarise(rows, GRID, ["B"])] == [1, 2]
        assert summarise(rows, GRID)[0]["idf1"] == pytest.approx(0.5)  # default: all

    def test_exact_ties_stay_in_grid_order(self):
        rows = [row("A", x, 0.5) for x in (3, 1, 2)]
        assert [s["x"] for s in summarise(rows, GRID, ["A"])] == [3, 1, 2]

    def test_every_configuration_needs_one_row_per_sequence(self):
        missing = [row("A", 1, 0.4), row("B", 1, 0.6), row("A", 2, 0.8)]
        with pytest.raises(ValueError, match="expected one for each"):
            summarise(missing, GRID, ["A", "B"])
        doubled = [row("A", 1, 0.4), row("A", 1, 0.6)]
        with pytest.raises(ValueError):
            summarise(doubled, GRID, ["A"])


def crossed_rows():
    """Configurations 1-3 each fail one sequence; 4 is decent on all three.

    Chosen on any two sequences, the configuration that did well on both wins
    -- and it is precisely the one that fails on the sequence left out. Chosen
    on all three, the steady configuration 4 wins. The in-sample estimate is
    therefore far rosier than any held-out one, by construction.
    """
    idf1 = {1: (0.9, 0.9, 0.1), 2: (0.9, 0.1, 0.9), 3: (0.1, 0.9, 0.9), 4: (0.7, 0.7, 0.7)}
    return [row(seq, x, scores[i], impure=x)
            for x, scores in idf1.items() for i, seq in enumerate("ABC")]


class TestCrossValidate:
    def test_each_fold_chooses_without_the_left_out_sequence(self):
        result = cross_validate(crossed_rows(), GRID)
        assert result["sequences"] == ["A", "B", "C"]
        assert result["configurations"] == 4
        folds = {f["held_out"]: f for f in result["folds"]}
        assert folds["A"]["tuned_on"] == ["B", "C"]
        assert {seq: f["chosen"] for seq, f in folds.items()} == {
            "A": {"x": 3, "y": 0.5}, "B": {"x": 2, "y": 0.5}, "C": {"x": 1, "y": 0.5}}
        for fold in folds.values():
            assert fold["held_out_metrics"]["idf1"] == pytest.approx(0.1)
            assert fold["tuned_on_idf1"] == pytest.approx(0.9)
            assert fold["held_out_rank"] == 4 and fold["held_out_best_idf1"] == 0.9
            assert fold["near_best"] == 1 and not fold["same_as_in_sample"]
        assert set(folds["B"]["held_out_metrics"]) == {
            "idf1", "mota", "idsw", "impure", "long_tracks", "links_correct", "links_wrong",
            "links_unknown", "median_coverage", "over_95", "people"}

    def test_aggregate_compares_with_the_in_sample_choice(self):
        result = cross_validate(crossed_rows(), GRID)
        assert result["in_sample"]["chosen"] == {"x": 4, "y": 0.5}
        assert result["in_sample"]["per_sequence"]["B"]["idf1"] == pytest.approx(0.7)
        assert result["aggregate"] == pytest.approx({
            "cv_mean_idf1": 0.1, "cv_mean_mota": 0.0, "cv_total_idsw": 60,
            "cv_total_impure": 3 + 2 + 1, "cv_total_long_tracks": 60,
            "cv_links_correct": 6, "cv_links_wrong": 3,
            "in_sample_mean_idf1": 0.7, "in_sample_mean_mota": 0.6, "in_sample_total_idsw": 120,
            "in_sample_total_impure": 12, "in_sample_total_long_tracks": 60,
            "in_sample_links_correct": 12, "in_sample_links_wrong": 3})

    def test_fold_uses_the_same_tie_break(self):
        # On A + B both configurations are within the tolerance; the one with
        # fewer shared tracks must win even though its IDF1 is lower.
        rows = [row("A", 1, 0.602, impure=9), row("B", 1, 0.602, impure=9),
                row("C", 1, 0.5),
                row("A", 2, 0.600, impure=1), row("B", 2, 0.600, impure=1),
                row("C", 2, 0.4)]
        folds = {f["held_out"]: f for f in cross_validate(rows, GRID)["folds"]}
        assert folds["C"]["chosen"]["x"] == 2 and folds["C"]["near_best"] == 2
        assert folds["C"]["held_out_metrics"]["idf1"] == pytest.approx(0.4)

    def test_needs_two_sequences(self):
        with pytest.raises(ValueError, match="at least two"):
            cross_validate([row("A", 1, 0.5), row("A", 2, 0.6)], GRID)

    def test_script_writes_the_result(self, tmp_path):
        tune = tmp_path / "tune_example.json"
        tune.write_text(json.dumps({"grid": {"x": [1, 2, 3, 4], "y": [0.5]},
                                    "rows": crossed_rows()}))
        done = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "cross_validate_tuning.py"),
             "--tune", str(tune)],
            check=True, capture_output=True, text=True)
        assert "mean IDF1" in done.stdout
        written = json.loads((tmp_path / "cv_tune_example.json").read_text())
        assert written["aggregate"]["cv_mean_idf1"] == pytest.approx(0.1)
        assert written["source"] == "tune_example.json"


@pytest.fixture(scope="module")
def committed():
    if not TUNE.is_file():
        pytest.skip("committed tuning grid not present")
    return json.loads(TUNE.read_text())


class TestCommittedGrid:
    """The shared rule reproduces what the tuning run chose and wrote."""

    def test_summary_matches_the_committed_one(self, committed):
        assert sequences_in(committed["rows"]) == list(VALIDATION)
        summary = summarise(committed["rows"], list(committed["grid"]), VALIDATION)
        assert len(summary) == len(committed["summary"])
        for mine, written in zip(summary, committed["summary"], strict=True):
            assert list(mine) == list(written)
            assert mine == pytest.approx(written)

    def test_choice_matches_the_committed_one(self, committed):
        grid = list(committed["grid"])
        chosen, near_best = select(summarise(committed["rows"], grid, VALIDATION))
        assert {k: chosen[k] for k in grid} == {k: committed["chosen"][k] for k in grid}
        assert chosen == pytest.approx(committed["chosen"])
        assert near_best == committed["near_best"]

    def test_in_sample_side_of_the_cross_validation_is_the_shipped_choice(self, committed):
        grid = list(committed["grid"])
        result = cross_validate(committed["rows"], grid)
        assert result["in_sample"]["chosen"] == {k: committed["chosen"][k] for k in grid}
        aggregate = result["aggregate"]
        assert aggregate["in_sample_mean_idf1"] == pytest.approx(committed["chosen"]["idf1"])
        assert aggregate["in_sample_mean_mota"] == pytest.approx(committed["chosen"]["mota"])
        assert aggregate["in_sample_total_impure"] == committed["chosen"]["impure"]
        assert aggregate["in_sample_links_wrong"] == committed["chosen"]["links_wrong"]
        assert [f["held_out"] for f in result["folds"]] == list(VALIDATION)
        json.dumps(result)  # serialisable as written by the script


def test_tolerance_reaches_every_selection_in_cross_validation():
    """A tolerance passed to cross_validate must change both fold and in-sample picks."""
    from mot.tuning import cross_validate

    # Config 1 is best on IDF1 everywhere by 0.004 but shares more tracks.
    rows = []
    for seq in ("A", "B", "C"):
        rows.append({"sequence": seq, "x": 1, "idf1": 0.604, "mota": 0.5, "idsw": 1,
                     "median_coverage": 0.5, "over_95": 0, "people": 1, "impure": 5,
                     "long_tracks": 9, "links_correct": 0, "links_wrong": 0,
                     "links_unknown": 0})
        rows.append({**rows[-1], "x": 2, "idf1": 0.600, "impure": 1})
    strict = cross_validate(rows, ["x"], tolerance=0.0)
    loose = cross_validate(rows, ["x"], tolerance=0.005)
    assert {f["chosen"]["x"] for f in strict["folds"]} == {1}
    assert {f["chosen"]["x"] for f in loose["folds"]} == {2}
    assert strict["in_sample"]["chosen"]["x"] == 1 and loose["in_sample"]["chosen"]["x"] == 2


def test_summarise_rejects_a_configuration_missing_from_the_requested_sequences():
    import pytest

    from mot.tuning import summarise

    base = {"idf1": 0.5, "mota": 0.5, "idsw": 0, "median_coverage": 0.5, "over_95": 0,
            "people": 1, "impure": 0, "long_tracks": 1, "links_correct": 0,
            "links_wrong": 0, "links_unknown": 0}
    rows = [{"sequence": "A", "x": 1, **base}, {"sequence": "B", "x": 1, **base},
            {"sequence": "B", "x": 2, **base}]
    with pytest.raises(ValueError):
        summarise(rows, ["x"], ["A"])
    with pytest.raises(ValueError):
        summarise([], ["x"], ["A"])
