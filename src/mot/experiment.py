"""Tracking from cached detections: the path every final result goes through.

    detections (cached) -> embeddings (cached) -> online tracker -> offline stage

Splitting the work this way means the slow stages, detection and embedding,
run once per sequence and model, while the tracker and its post-processing,
which take seconds, can be re-run for every ablation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from .data.mot16 import Sequence
from .detect.cache import SequenceDetections
from .pipeline import crop_people
from .reid.siamese import SiameseNetwork, embed_crops
from .track.offline import (
    StitchConfig,
    StitchLink,
    Tracklet,
    TrackRow,
    postprocess,
    tracklets_from_tracks,
)
from .track.tracker import FINAL_CONFIG, Tracker

#: Offline-stage settings for the final results and video, chosen together
#: with ``FINAL_CONFIG`` by ``scripts/tune_tracker.py`` on the held-out
#: sequences: among configurations within 0.005 of the best mean IDF1, the
#: one with the fewest tracks shared between people. See docs/RESULTS.md.
FINAL_OFFLINE = dict(
    max_interpolation_gap=40,
    min_length=15,
    stitch_config=StitchConfig(max_appearance_distance=0.25),
)


def run_final(
    detections: SequenceDetections, frames: list[int], embeddings: np.ndarray
) -> TrackingRun:
    """The final configuration, exactly as evaluated and as rendered."""
    return run_tracker(detections, frames, embeddings, FINAL_CONFIG, offline=True,
                       **FINAL_OFFLINE)


def run_name(detector: str, reid: str, flip: bool = False) -> str:
    """Name of one detector + Re-ID combination, e.g. ``finetuned_reid_resnet18``.

    It names both the embedding cache directory and the evaluation file stem.
    Flipped embeddings are different numbers from the same checkpoint, so they
    get their own name: a cache written with one setting must never be read
    back as the other.
    """
    return f"{detector}_{reid}" + ("_flip" if flip else "")


def embed_detections(
    model: SiameseNetwork,
    sequence: Sequence,
    detections: SequenceDetections,
    min_score: float = 0.0,
    device: torch.device | None = None,
    progress: bool = True,
    flip: bool = False,
) -> np.ndarray:
    """Appearance embedding for every cached box with score >= ``min_score``.

    Rows for boxes below the floor are left as zeros and never read. ``flip``
    adds the mirror-image test-time augmentation described in ``embed_crops``.
    """
    embeddings = np.zeros((len(detections.scores), model.embedding_dim), dtype=np.float32)
    frames = np.unique(detections.frames)
    iterator = frames
    if progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(frames, desc=f"embed {sequence.name}", unit="frame")
        except ImportError:
            pass
    for frame in iterator:
        index = np.flatnonzero((detections.frames == frame) & (detections.scores >= min_score))
        if len(index) == 0:
            continue
        image = Image.open(sequence.frame_path(int(frame))).convert("RGB")
        crops = crop_people(image, detections.boxes[index])
        embeddings[index] = embed_crops(model, crops, device=device, flip=flip).numpy()
    return embeddings


@dataclass
class TrackingRun:
    """Everything one configuration produced on one sequence."""

    online: dict[int, tuple[np.ndarray, list[int]]]   # what the online tracker reported
    rows: list[TrackRow]                              # after the offline stage
    links: list[StitchLink] = field(default_factory=list)
    tracker_seconds: float = 0.0
    #: Tracklets as the online tracker left them, before any stitching.
    tracklets: list[Tracklet] = field(default_factory=list)

    def predictions(self) -> dict[int, tuple[np.ndarray, list[int]]]:
        by_frame: dict[int, tuple[list, list]] = {}
        for row in self.rows:
            boxes, ids = by_frame.setdefault(row.frame, ([], []))
            boxes.append(row.box)
            ids.append(row.track_id)
        return {
            f: (np.array(b, dtype=np.float32).reshape(-1, 4), ids)
            for f, (b, ids) in by_frame.items()
        }


def run_tracker(
    detections: SequenceDetections,
    frames: list[int],
    embeddings: np.ndarray | None = None,
    tracker_kwargs: dict | None = None,
    offline: bool = True,
    stitch_config: StitchConfig | None = None,
    max_interpolation_gap: int = 60,
    min_length: int = 0,
    enable_stitch: bool = True,
    use_scores: bool = True,
) -> TrackingRun:
    """Run the online tracker over cached detections, then the offline stage.

    The tracker sees only boxes at or above its lowest threshold. With
    ``use_scores=False`` it receives just the high-confidence boxes and no
    scores, which is exactly the midterm pipeline.
    """
    kwargs = dict(tracker_kwargs or {})
    tracker = Tracker(**kwargs)
    floor = min(tracker.low_score_threshold, tracker.high_score_threshold)
    if not use_scores:
        floor = tracker.high_score_threshold

    online: dict[int, tuple[np.ndarray, list[int]]] = {}
    started = time.perf_counter()
    for frame in frames:
        index = np.flatnonzero((detections.frames == frame) & (detections.scores >= floor))
        boxes = detections.boxes[index]
        scores = detections.scores[index] if use_scores else None
        frame_embeddings = (
            embeddings[index] if embeddings is not None and tracker.appearance_weight > 0
            else None
        )
        tracks = tracker.update(boxes, frame_embeddings, scores)
        online[frame] = (
            np.array([t.box for t in tracks], dtype=np.float32).reshape(-1, 4),
            [t.track_id for t in tracks],
        )
    elapsed = time.perf_counter() - started

    if offline:
        rows, links = postprocess(
            tracker.all_confirmed_tracks(),
            stitch_config=stitch_config,
            max_interpolation_gap=max_interpolation_gap,
            min_length=min_length,
            enable_stitch=enable_stitch and embeddings is not None,
        )
    else:
        rows = [
            TrackRow(f, tid, box, 1.0, False)
            for f, (boxes, ids) in online.items()
            for box, tid in zip(boxes, ids, strict=True)
        ]
        links = []
    return TrackingRun(online=online, rows=rows, links=links,
                       tracker_seconds=time.perf_counter() - started if offline else elapsed,
                       tracklets=tracklets_from_tracks(tracker.all_confirmed_tracks()))
