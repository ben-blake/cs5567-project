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
| Tracking video, MOT16 test sequence | see [docs/RESULTS.md](docs/RESULTS.md#final-video) for the link and target |
| Report (PDF, letter, 10 pt, ≥ 4 pages) | [report/report.pdf](report/report.pdf), source in [report/](report/) |
| Final presentation | [slides/final.pdf](slides/final.pdf), speaker notes in [slides/FINAL_NOTES.md](slides/FINAL_NOTES.md) |

## How it works

```
frames ─► Faster R-CNN (ResNet-50-FPN, heads fine-tuned) ─► person boxes + scores
                                         │
                          crop 128x64 ─► Siamese branch (ResNet-18) ─► 128-d embedding
                                         │
          online:  Kalman predict ─► Hungarian on IoU + appearance (score ≥ 0.7)
                                 ─► second pass on IoU for low-score boxes (0.3–0.7)
                                         │
          offline: stitch tracklets (appearance + motion + gap gates) ─► interpolate gaps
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
scripts/         download, train, cache, evaluate, render
notebooks/       final.ipynb (the full pipeline), midterm_demo.ipynb
report/          LaTeX report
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

No weights are committed (the assignment forbids it; they are 160 MB). There are
two kinds:

- **Pretrained** weights (COCO Faster R-CNN, ImageNet ResNet-18) download
  automatically from torchvision on first use.
- **Our fine-tuned** weights are produced by the two training scripts below in
  about 25 minutes on an A100. They are written to `checkpoints/`
  (`MOT_CKPT` overrides the location).

## Reproducing the results

The simplest path is the notebook: open `notebooks/final.ipynb` in Colab, choose a
GPU runtime, and run all cells. It runs the steps below in order.

```bash
# 1. Data: MOT16 (1.9 GB)
python scripts/download_data.py --mot16

# 2. Train (GPU). Held-out sequences MOT16-02/09/11 are never used for training.
python scripts/train_detector.py --epochs 4                 # -> checkpoints/detector_finetuned.pt
python scripts/train_reid.py --backbone resnet18 --epochs 20 # -> checkpoints/reid_resnet18.pt

# 3. Cache detections (GPU recommended: ~0.05 s/frame on an A100, ~2.8 s/frame on a laptop CPU)
python scripts/cache_detections.py --sequence MOT16-02 MOT16-09 MOT16-11 MOT16-01 \
    --detector-checkpoint checkpoints/detector_finetuned.pt

# 4. Metrics on the held-out sequences: the midterm-to-final ablation ladder
python scripts/evaluate_tracking.py --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18.pt          # -> outputs/eval/*.json

# 5. The final video on a test sequence
python scripts/final_video.py --sequence MOT16-01 --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18.pt --list   # candidate targets
python scripts/final_video.py --sequence MOT16-01 --detector finetuned \
    --reid-checkpoint checkpoints/reid_resnet18.pt --target ID
```

Paths default to `data/`, `checkpoints/` and `outputs/` in the repository
(`/content/...` on Colab); override with `MOT_DATA`, `MOT_CKPT`, `MOT_OUT`.

## Results

See [docs/RESULTS.md](docs/RESULTS.md) for every number, how it was measured, and
the ablation. The report's self-evaluation is built from the same files.

## Tests

```bash
pytest -q
ruff check src tests scripts
```

Both run in CI on every pull request.

## Team

| Name              | Role                       | Owns                                      |
| ----------------- | -------------------------- | ----------------------------------------- |
| Ben Blake         | Detection & tracking       | `detect/`, `track/`, `pipeline.py`, CI    |
| Geethika Padamati | Data pipeline              | `data/` — parsing, datasets, augmentation |
| Tina Nguyen       | Re-identification          | `reid/` — Siamese network, training       |
| Sanjana Aileni    | Evaluation & visualization | `eval/`, `viz/`, demo video               |
