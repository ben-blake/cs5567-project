# cs5567-project

Single-target pedestrian tracking on MOT16: a Faster R-CNN detector, a Siamese
re-identification network, a Kalman/Hungarian tracker, and an offline stage that
links broken tracklets and fills short gaps.

Course project for COMP-SCI 5567 (Deep Learning), University of Missouri–Kansas City.
Group 4.

## Deliverables

| Deliverable | Where |
| --- | --- |
| Source code (no weights) | this repository |
| Tracking video: MOT16-08 (test), target ID 3, all 625 frames | not committed (only the two midterm demo clips are tracked); `scripts/final_video.py --target 3 --target-only` for the target alone, without the flag for all tracks; see [docs/RESULTS.md](docs/RESULTS.md#final-video) |
| Report (PDF, US letter, 10 pt, 8 pages) | [report/report.pdf](report/report.pdf), LaTeX source in [report/](report/) |
| Final presentation | [slides/final.pdf](slides/final.pdf), speaker notes and Q&A in [slides/FINAL_NOTES.md](slides/FINAL_NOTES.md) |

## How it works

```
frames ─► Faster R-CNN (ResNet-50-FPN, heads fine-tuned) ─► person boxes + scores
                                         │
                   crop 128x64 ─► Siamese branch (ResNet-18) ─► 128-d embedding
                                         │
  online:  Kalman predict ─► Hungarian on IoU + appearance, gated (IoU ≥ 0.6, distance ≤ 0.2)
                                         │
  offline: stitch tracklets (appearance + motion + size gates) ─► interpolate gaps ≤ 40 frames
                                         │
                                         ▼
                           MOT16 tracks.txt + target video
```

Detection and embedding are cached per sequence, so every tracker experiment
re-runs in seconds without touching the networks.

## Repository structure

```
src/mot/
  data/          MOT16 parsing, datasets, augmentation
  detect/        Faster R-CNN, fine-tuning, detection cache
  reid/          Siamese network (small CNN or ResNet-18), contrastive loss, rank-1/mAP
  track/         tracker.py (online), offline.py (stitching, interpolation)
  eval/          metrics.py (readable CLEAR-MOT), benchmark.py (motmetrics, IDF1, per-target coverage)
  viz/           drawing helpers
  experiment.py  tracking from cached detections
  splits.py      train / held-out validation / test sequences
scripts/         download, train, cache, evaluate, tune, benchmark, render, report numbers
notebooks/       final.ipynb (the full pipeline), midterm_demo.ipynb
report/          LaTeX report; data/ holds the measured results it is generated from
slides/          Beamer decks and speaker notes
docs/            measured results and guides
tests/           unit tests, run in CI
```

## Setup

Python 3.10+. The full pipeline was run on Google Colab (A100); everything except
training and detection runs comfortably on a laptop CPU.

```bash
git clone https://github.com/ben-blake/cs5567-project.git
cd cs5567-project
pip install -r requirements.txt && pip install -e .     # or: uv venv && uv pip install -e ".[final,dev]"
```

### Model weights

No weights are committed (the assignment forbids it; the detector alone is
160 MB). There are two kinds:

- **Pretrained** weights (COCO Faster R-CNN, ImageNet ResNet-18) download
  automatically from torchvision on first use.
- **Our fine-tuned** weights are produced by the two training scripts below,
  about 20 minutes on an A100, and written to `checkpoints/` (`MOT_CKPT`
  overrides the location).

## Reproducing the results

The simplest path is the notebook: open `notebooks/final.ipynb` in Colab, choose a
GPU runtime, and run all cells. It runs the steps below in order, plus the
ablation models and checks the report also uses; the commands below cover the
final system only.

```bash
# 1. Data: MOT16 (1.9 GB) and Market-1501 (150 MB)
python scripts/download_data.py --mot16 --market1501

# 2. Train (GPU). Held-out sequences MOT16-02/09/11 are never used for training.
python scripts/train_detector.py --epochs 4      # -> checkpoints/detector_finetuned.pt
python scripts/train_reid.py --backbone resnet18 --epochs 30 --pairs 19200 \
    --batch-pairs --last-stride 1 --market1501   # -> checkpoints/reid_resnet18_hard_market_batch.pt

# 3. Cache detections (A100 ~0.05 s/frame; laptop CPU ~2.8 s/frame)
python scripts/cache_detections.py --sequence MOT16-02 MOT16-09 MOT16-11 MOT16-08 \
    --detector-checkpoint checkpoints/detector_finetuned.pt

# 4. Metrics on the held-out sequences: the midterm-to-final ablation ladder
python scripts/evaluate_tracking.py --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18_hard_market_batch.pt

# 5. Tracker grid search and speed
python scripts/tune_tracker.py --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18_hard_market_batch.pt
python scripts/benchmark_speed.py --sequence MOT16-09 \
    --detector-checkpoint checkpoints/detector_finetuned.pt \
    --reid-checkpoint checkpoints/reid_resnet18_hard_market_batch.pt

# 6. The final video on the test sequence
python scripts/final_video.py --sequence MOT16-08 --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18_hard_market_batch.pt --list
python scripts/final_video.py --sequence MOT16-08 --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18_hard_market_batch.pt --target 3

# 7. Report numbers and figures, from the collected results
python scripts/report_numbers.py --results report/data \
    --video report/data/outputs/final/MOT16-08/target_3.json --out report/numbers.tex
```

Paths default to `data/`, `checkpoints/` and `outputs/` in the repository
(`/content/...` on Colab); override with `MOT_DATA`, `MOT_CKPT`, `MOT_OUT`.

## Results

On the three held-out sequences (MOT16-02, 09, 11), measured with py-motmetrics:

| | Midterm system | Final system |
| --- | --- | --- |
| IDF1 | 0.460 | **0.627** |
| MOTA | 0.440 | **0.548** |
| People held by one ID for ≥ 90% of their frames | 7 / 94 | **20 / 94** |

On MOT16-08 (test), target ID 3 keeps a box and the same ID in all 625 frames,
through two occlusions; 36 of the boxes are interpolated and drawn dashed.
Cross-validated (tuned on two held-out sequences, scored on the third), IDF1
is 0.608. Known weaknesses: 51 of 176 checkable tracklet links join two
different people, interpolated boxes are on the hidden person 56% of the time,
and the Re-ID embedding is weak (rank-1 0.42). Everything, including
the ablation and how the target was chosen, is in
[docs/RESULTS.md](docs/RESULTS.md); the report is generated from the same data.

## Tests

```bash
pytest -q
ruff check src tests scripts
```

Both run in CI on every pull request.

## Use of AI tools

We used an AI coding assistant (Claude, by Anthropic, via Claude Code) in the
final phase of the project:

- **Review and learning:** it reviewed code and explained the methods we used
  (Kalman filtering, CLEAR-MOT and IDF1, contrastive loss).

## Team

| Name              | Role                       | Owns                                      |
| ----------------- | -------------------------- | ----------------------------------------- |
| Ben Blake         | Detection & tracking       | `detect/`, `track/`, `pipeline.py`, CI    |
| Geethika Padamati | Data pipeline              | `data/` — parsing, datasets, augmentation |
| Tina Nguyen       | Re-identification          | `reid/` — Siamese network, training       |
| Sanjana Aileni    | Evaluation & visualization | `eval/`, `viz/`, demo video               |
