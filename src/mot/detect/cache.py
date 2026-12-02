"""Run the detector once per sequence and keep the boxes on disk.

Detection is the expensive stage -- seconds per frame on a CPU -- while
association is milliseconds. Caching every box above a low score floor lets
the tracker be tuned, ablated and re-run without touching the detector again,
and lets the two-stage association see the low-confidence boxes it needs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..data.mot16 import Sequence
from .faster_rcnn import COCO_PERSON, detect


@dataclass
class SequenceDetections:
    """Every person box the detector produced for one sequence."""

    sequence: str
    frames: np.ndarray      # (N,) frame number of each box
    boxes: np.ndarray       # (N, 4) xyxy, 0-indexed pixels
    scores: np.ndarray      # (N,)
    seconds_per_frame: float = 0.0
    device: str = ""

    def for_frame(self, frame: int, min_score: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        keep = (self.frames == frame) & (self.scores >= min_score)
        return self.boxes[keep], self.scores[keep]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sequence=self.sequence,
            frames=self.frames,
            boxes=self.boxes,
            scores=self.scores,
            seconds_per_frame=self.seconds_per_frame,
            device=self.device,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SequenceDetections:
        data = np.load(path, allow_pickle=False)
        return cls(
            sequence=str(data["sequence"]),
            frames=data["frames"],
            boxes=data["boxes"],
            scores=data["scores"],
            seconds_per_frame=float(data["seconds_per_frame"]),
            device=str(data["device"]),
        )


def detect_sequence(
    model: torch.nn.Module,
    sequence: Sequence,
    frames: list[int],
    min_score: float = 0.1,
    person_label: int = COCO_PERSON,
    device: torch.device | None = None,
    progress: bool = True,
) -> SequenceDetections:
    """Detect people in ``frames`` of ``sequence``, keeping boxes >= ``min_score``."""
    iterator = frames
    if progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(frames, desc=f"detect {sequence.name}", unit="frame")
        except ImportError:
            pass

    all_frames, all_boxes, all_scores = [], [], []
    started = time.perf_counter()
    for frame in iterator:
        image = Image.open(sequence.frame_path(frame)).convert("RGB")
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        result = detect(
            model, [tensor], score_threshold=min_score, person_label=person_label, device=device
        )[0]
        boxes = result["boxes"].numpy().astype(np.float32)
        all_boxes.append(boxes)
        all_scores.append(result["scores"].numpy().astype(np.float32))
        all_frames.append(np.full(len(boxes), frame, dtype=np.int32))
    elapsed = time.perf_counter() - started

    return SequenceDetections(
        sequence=sequence.name,
        frames=np.concatenate(all_frames) if all_frames else np.zeros(0, np.int32),
        boxes=np.concatenate(all_boxes).reshape(-1, 4) if all_boxes else np.zeros((0, 4)),
        scores=np.concatenate(all_scores) if all_scores else np.zeros(0, np.float32),
        seconds_per_frame=elapsed / max(1, len(frames)),
        device=str(device) if device is not None else "",
    )
