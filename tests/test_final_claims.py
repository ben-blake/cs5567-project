"""The final report and deck must agree with the code and the measured data.

Numbers reach both documents only through ``report/numbers.tex``, which
``scripts/report_numbers.py`` generates from the JSON under ``report/data``.
These tests fail if the committed numbers are stale, if the shipped tracker
configuration is not the one the tuning run chose, or if a document uses a
number that is not defined.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
DATA = REPORT / "data"
EVAL = DATA / "outputs" / "eval"
FINAL = "finetuned_reid_resnet18_hard_market_batch"

pytestmark = pytest.mark.skipif(not EVAL.is_dir(), reason="measured data not present")


def test_shipped_configuration_is_the_tuned_one():
    from mot.experiment import FINAL_OFFLINE
    from mot.track.tracker import FINAL_CONFIG

    chosen = json.loads((EVAL / f"tune_{FINAL}.json").read_text())["chosen"]
    assert FINAL_CONFIG["iou_threshold"] == chosen["iou_threshold"]
    assert FINAL_CONFIG["max_age"] == chosen["max_age"]
    assert FINAL_CONFIG["max_appearance_distance"] == chosen["online_appearance_gate"]
    assert FINAL_CONFIG["low_score_threshold"] == chosen["low_score_threshold"]
    assert FINAL_OFFLINE["stitch_config"].max_appearance_distance == chosen["stitch_distance"]


def test_final_evaluation_reproduces_the_tuning_result():
    """The ladder's final row and the grid's chosen row are the same experiment."""
    chosen = json.loads((EVAL / f"tune_{FINAL}.json").read_text())["chosen"]
    sequences = json.loads((EVAL / f"{FINAL}.json").read_text())["sequences"].values()
    final = [s["configs"]["+ Re-ID stitching (final)"] for s in sequences]
    assert sum(c["idf1"] for c in final) / len(final) == pytest.approx(chosen["idf1"], abs=1e-6)
    assert sum(c["impure_tracks"] for c in final) == chosen["impure"]


def test_committed_numbers_are_up_to_date(tmp_path):
    out = tmp_path / "numbers.tex"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "report_numbers.py"), "--results", str(DATA),
         "--video", str(DATA / "outputs" / "final" / "MOT16-08" / "target_3.json"),
         "--out", str(out)],
        check=True, capture_output=True,
    )
    for name in ("numbers.tex", "table_ablation.tex", "table_reid.tex",
                 "table_reid_slides.tex", "table_sequences.tex"):
        assert (tmp_path / name).read_text() == (REPORT / name).read_text(), (
            f"report/{name} is stale; re-run scripts/report_numbers.py")


def test_target_has_a_box_in_every_frame_of_the_video():
    video = json.loads((DATA / "outputs/final/MOT16-08/target_3.json").read_text())
    rows = (DATA / "outputs/final/MOT16-08/target_3.csv").read_text().splitlines()[1:]
    frames = [int(r.split(",")[0]) for r in rows]
    assert frames == list(range(video["target_first_frame"], video["target_last_frame"] + 1))
    assert video["target_frames_without_box_inside_span"] == 0
    assert sum(r.endswith(",1") for r in rows) == video["target_interpolated_in_video"]


#: Capitalised commands that belong to LaTeX or its packages, not to numbers.tex.
LATEX = {"Large", "LaTeX", "TeX", "IfFileExists", "Stealth"}


@pytest.mark.parametrize("path", [
    REPORT / "report.tex", REPORT / "challenges.tex", REPORT / "evaluation.tex",
    REPORT / "conclusion.tex", ROOT / "slides" / "final.tex",
], ids=lambda p: p.name)
def test_every_number_macro_is_defined(path):
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", (REPORT / "numbers.tex").read_text()))
    # The lookbehind skips a LaTeX line break followed by a capitalised word,
    # as in a diagram label that breaks before "Hungarian".
    used = set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z]+)", path.read_text())) - LATEX
    assert used <= defined, f"{path.name} uses undefined macros: {sorted(used - defined)}"
