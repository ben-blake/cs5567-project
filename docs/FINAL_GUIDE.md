# Final guide

Where every final deliverable is, what is left to do by hand, and how to
re-run anything.

---

## What the final requires, and where it is

| Requirement | Status | Where |
| --- | --- | --- |
| Source code, no model weights | Done | this repository; `git ls-files` contains no weights |
| Tracking video, one target, MOT16 **test** sequence | Done, needs uploading | `outputs/final/MOT16-08/MOT16-08_target3_only.mp4` (target only; submit this) and `..._tracking.mp4` (all tracks); not in git |
| PDF report, >= 4 pages, letter, font <= 11 pt | Done | [report/report.pdf](../report/report.pdf): 8 pages, letter, 10 pt |
| Abstract, introduction | Done | report sections Abstract, 1 |
| Methodology | Done | report section 2 |
| Challenges and how we solved them | Done | report section 3 |
| Self-evaluation, citations | Done | report section 4, References (24 entries) |
| Final presentation | Done, needs rehearsing | [slides/final.pdf](../slides/final.pdf), [slides/FINAL_NOTES.md](../slides/FINAL_NOTES.md) |
| Individual anonymous questionnaire | **Each member, separately** | Canvas |

## Still to do by hand

1. **Upload the video.** Submit the target-only file (17 MB); the all-tracks
   version can go alongside as context. Either attach to Canvas or upload
   it to Drive / YouTube (unlisted) and paste the link into the submission.
   The project rule is that generated video is never committed.
2. **Read the report as a team.** Each owner should check their section says
   what they would say. The numbers are generated, the prose is not.
3. **Rehearse the talk once, timed, standing.** Timings are in
   [slides/FINAL_NOTES.md](../slides/FINAL_NOTES.md). Put the video file on the
   presenting laptop; do not stream it.
4. **Zip the source for Canvas** (about 26 MB; leaves out the midterm demo
   clips, the only video in the repository):
   `git archive --format=zip -o cs5567-group4-source.zip HEAD -- . ':(exclude)slides/figures/*.mp4'`
5. **Everyone submits the questionnaire individually.**

## The result in one paragraph

On the MOT16-08 test sequence, target ID 3 has a box with the same ID in all
625 frames, through two occlusions; 36 of those boxes are interpolated and
drawn dashed. On held-out training sequences the final system reaches IDF1
0.627 and MOTA 0.548, against 0.460 and 0.440 for the midterm system. Full
numbers, the ablation and the known weaknesses are in [RESULTS.md](RESULTS.md).

---

## Running things

### The notebook (the main path)

1. <https://colab.research.google.com> → **GitHub** tab → `ben-blake/cs5567-project`
   → `notebooks/final.ipynb`
2. **Runtime → Change runtime type → GPU.** Measured on an A100; a T4 works and
   is slower.
3. **Runtime → Run all**, then set `TARGET` in section 8 from the printed list.

| Step | Time on an A100 |
| --- | --- |
| Install, MOT16 download | ~3 min |
| Fine-tune detector heads (4 epochs) | ~14 min |
| Train Re-ID (30 epochs) | ~12 min |
| Cache detections, 10 sequences, both detectors | ~12 min |
| Evaluate, tune (288 configurations) | ~15 min |
| Render the video | ~1 min |

### From the command line

The same steps as scripts, in order, are listed in the
[README](../README.md#reproducing-the-results).

### Regenerating the report's numbers and figures

Numbers reach the report and slides only through `report/numbers.tex`:

```bash
python scripts/report_numbers.py --results report/data \
    --video report/data/outputs/final/MOT16-08/target_3.json --out report/numbers.tex
python scripts/make_figures.py --results <your results folder> \
    --video-json <your results folder>/outputs/final/MOT16-08/target_3.json
```

`tests/test_final_claims.py` fails if the committed numbers are stale, if the
shipped tracker configuration is not the one the tuning run chose, or if a
document uses a number that is not defined.

### Building the PDFs

No LaTeX needed: **Actions tab → Slides and report → Artifacts**. Locally,
`make` in `report/` and in `slides/`. On Overleaf, upload the `report/` folder
and compile `report.tex`.

### Tests

```bash
uv venv && uv pip install -e ".[final,dev]"
uv run pytest -q
uv run ruff check src tests scripts
```

### When something breaks

| Symptom | Cause | Fix |
| --- | --- | --- |
| `No module named mot` | Install cell skipped | Re-run the setup cell; it adds `src/` to `sys.path` |
| CUDA out of memory | Another notebook holds the GPU | Runtime → Disconnect and delete runtime |
| MOT16 download stalls | motchallenge.net is slow | Re-run; it resumes |
| Everything is slow | Running on CPU | The setup cell should print a GPU name |
| Market-1501 download fails | Google Drive rate limit | Re-run later; without it Re-ID rank-1 falls from 0.42 to 0.25 |
| `sequence ... not cached` | Detections not cached for that detector | Run `scripts/cache_detections.py` for it first |
