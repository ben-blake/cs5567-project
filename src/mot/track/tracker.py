"""Online tracking by detection.

Each frame, detections are matched to existing tracks with the Hungarian
algorithm over a cost that blends box overlap (where is it?) with appearance
distance (what does it look like?). Overlap alone fails when people cross or
occlude each other; appearance alone drifts between similar-looking people.
Together they cover each other's failure modes.

A track survives a few frames without a match, so a short occlusion does not
end it and restart a new id.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

try:  # SciPy ships with Colab; fall back to a greedy match if it is missing.
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of ``xyxy`` boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float32)[None, :, :]  # (1, M, 4)

    left = np.maximum(a[..., 0], b[..., 0])
    top = np.maximum(a[..., 1], b[..., 1])
    right = np.minimum(a[..., 2], b[..., 2])
    bottom = np.minimum(a[..., 3], b[..., 3])

    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)

    union = area_a + area_b - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def centre_distance_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Centre-to-centre distance, in units of the first box's diagonal.

    Normalising by size makes one threshold work for a pedestrian close to the
    camera and one far away, where the same pixel distance means very
    different things.
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    centre_a = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], axis=1)
    centre_b = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)
    pixels = np.linalg.norm(centre_a[:, None, :] - centre_b[None, :, :], axis=2)

    diagonal = np.hypot(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1])
    return (pixels / np.maximum(diagonal, 1e-6)[:, None]).astype(np.float32)


def _assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment, Hungarian when SciPy is present."""
    if cost.size == 0:
        return []
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist(), strict=True))

    # Greedy fallback: repeatedly take the cheapest remaining pair.
    pairs, used_rows, used_cols = [], set(), set()
    for row, col in np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]:
        if row not in used_rows and col not in used_cols:
            pairs.append((int(row), int(col)))
            used_rows.add(row)
            used_cols.add(col)
    return pairs


class KalmanBoxFilter:
    """Constant-velocity Kalman filter over ``(cx, cy, aspect, height)``.

    The state and noise model follow SORT and Deep SORT: position noise scales
    with box height, so a pedestrian near the camera is allowed to move more
    pixels per frame than one far away. Compared with the plain velocity
    extrapolation above, the filter also tracks its own uncertainty, which
    grows while a track goes unobserved instead of trusting a stale guess.
    """

    _std_position = 1.0 / 20
    _std_velocity = 1.0 / 160

    def __init__(self, box: np.ndarray):
        measurement = self.to_xyah(box)
        self.mean = np.concatenate([measurement, np.zeros(4)])
        h = measurement[3]
        std = np.array(
            [2 * self._std_position * h, 2 * self._std_position * h, 1e-2,
             2 * self._std_position * h, 10 * self._std_velocity * h,
             10 * self._std_velocity * h, 1e-5, 10 * self._std_velocity * h]
        )
        self.covariance = np.diag(std**2)
        self._motion = np.eye(8)
        self._motion[:4, 4:] = np.eye(4)
        self._observe = np.eye(4, 8)

    @staticmethod
    def to_xyah(box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
        return np.array([x1 + w / 2, y1 + h / 2, w / h, h])

    @staticmethod
    def to_xyxy(xyah: np.ndarray) -> np.ndarray:
        cx, cy, a, h = xyah[:4]
        h = max(h, 1e-3)
        w = max(a, 1e-3) * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    def predict(self) -> None:
        h = self.mean[3]
        std = np.array(
            [self._std_position * h, self._std_position * h, 1e-2, self._std_position * h,
             self._std_velocity * h, self._std_velocity * h, 1e-5, self._std_velocity * h]
        )
        self.mean = self._motion @ self.mean
        self.covariance = self._motion @ self.covariance @ self._motion.T + np.diag(std**2)

    def update(self, box: np.ndarray) -> None:
        measurement = self.to_xyah(box)
        h = self.mean[3]
        std = np.array([self._std_position * h, self._std_position * h, 1e-1,
                        self._std_position * h])
        projected_cov = self._observe @ self.covariance @ self._observe.T + np.diag(std**2)
        gain = self.covariance @ self._observe.T @ np.linalg.inv(projected_cov)
        self.mean = self.mean + gain @ (measurement - self._observe @ self.mean)
        self.covariance = (np.eye(8) - gain @ self._observe) @ self.covariance

    @property
    def box(self) -> np.ndarray:
        return self.to_xyxy(self.mean)


@dataclass
class Observation:
    """One frame in which a track was matched to a detection."""

    frame: int
    box: np.ndarray
    score: float
    embedding: np.ndarray | None


@dataclass
class Track:
    """One tracked person."""

    track_id: int
    box: np.ndarray                      # xyxy, last observed
    #: Recent appearance embeddings; a gallery is steadier than the latest one.
    gallery: deque = field(default_factory=lambda: deque(maxlen=30))
    hits: int = 1                        # successful matches so far
    age: int = 1                         # frames since the track was created
    time_since_update: int = 0           # frames since the last match
    confirmed: bool = False
    history: list[tuple[int, np.ndarray]] = field(default_factory=list)
    #: Pixels per frame, smoothed. Without this the box freezes while the
    #: person keeps walking, so a track becomes unmatchable within a few
    #: frames of being missed.
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    #: Set when the tracker runs with ``kalman=True``.
    kalman: KalmanBoxFilter | None = None
    #: Every matched frame, kept for offline post-processing.
    observations: list[Observation] = field(default_factory=list)

    def update(
        self,
        box: np.ndarray,
        embedding: np.ndarray | None,
        frame: int,
        score: float = 1.0,
    ) -> None:
        box = np.asarray(box, dtype=np.float32)
        if self.kalman is not None:
            self.kalman.update(box)
        self.observations.append(
            Observation(frame, box.copy(), float(score),
                        None if embedding is None else np.asarray(embedding, np.float32))
        )

        if self.history:
            last_frame, last_box = self.history[-1]
            elapsed = max(1, frame - last_frame)
            observed = (box - last_box) / elapsed
            # Exponential smoothing: one noisy detection should not swing the
            # estimate, but the track must still follow a turn.
            self.velocity = (
                observed.astype(np.float32)
                if self.hits <= 1
                else (0.6 * self.velocity + 0.4 * observed).astype(np.float32)
            )

        self.box = box
        if embedding is not None:
            self.gallery.append(np.asarray(embedding, dtype=np.float32))
        self.hits += 1
        self.time_since_update = 0
        self.history.append((frame, self.box.copy()))

    def predicted_box(self, max_extrapolation: int = 15) -> np.ndarray:
        """Where this track should be now, given its last observation.

        Extrapolation is capped: beyond a point a constant-velocity guess is
        worse than no guess, and appearance should take over.
        """
        if self.kalman is not None:
            return self.kalman.box
        steps = min(self.time_since_update, max_extrapolation)
        if steps == 0:
            return self.box
        return (self.box + self.velocity * steps).astype(np.float32)

    def mark_missed(self) -> None:
        self.time_since_update += 1

    def appearance_distance(self, embeddings: np.ndarray) -> np.ndarray:
        """Cosine distance from each embedding to this track's gallery.

        Takes the *minimum* over the gallery: matching any recent appearance is
        enough, which tolerates pose and lighting changes.
        """
        if not self.gallery or len(embeddings) == 0:
            return np.full(len(embeddings), 0.5, dtype=np.float32)
        gallery = np.stack(self.gallery)                 # (G, D), unit norm
        similarity = np.asarray(embeddings) @ gallery.T  # (N, G)
        return (1.0 - similarity.max(axis=1)).astype(np.float32)


class Tracker:
    """Online tracker with appearance-gated Hungarian association.

    Args:
        max_age: frames a track survives unmatched before deletion.
        min_hits: matches needed before a track is reported (suppresses
            one-frame false positives).
        iou_threshold: minimum overlap for a match to be allowed.
        appearance_weight: 0 = motion only, 1 = appearance only.
        max_appearance_distance: cosine distance above which a pair is
            rejected outright, whatever the overlap says.
        reid_rescue_distance: cosine distance below which appearance alone can
            justify a match that overlap would have rejected, letting a track
            survive an occlusion it moved during. **Defaults to 0, disabled.**
        rescue_radius: how far an appearance rescue may reach, in box
            diagonals. People do not teleport, so a rescue still has to be
            spatially plausible however well the embeddings agree.
        motion_prediction: match against where a track should be rather than
            where it was last seen, by linear extrapolation. **Defaults to False.**
        kalman: predict with a constant-velocity Kalman filter instead (SORT).
            Takes precedence over ``motion_prediction``. **Defaults to False.**
        high_score_threshold: with ``scores`` passed to :meth:`update`,
            detections at or above this score take part in the first,
            appearance-aware association and may start new tracks.
        low_score_threshold: detections between this and the high threshold
            are kept for a second pass that only *continues* existing tracks,
            on overlap alone (ByteTrack). A partly occluded person often
            scores low; dropping those boxes is what breaks a track.
        low_iou_threshold: minimum overlap for that second pass.

    The midterm configuration is the default, so earlier results reproduce.
    Re-acquisition on its own made MOT16-02 worse at 0.40 recall (see
    docs/RESULTS.md). The final configuration, :data:`FINAL_CONFIG`, adds
    the Kalman filter, tightens the gates, and leaves long-gap recovery to
    the offline stage in :mod:`mot.track.offline`, where both ends of a gap are
    known before a decision is made.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        appearance_weight: float = 0.5,
        max_appearance_distance: float = 0.6,
        reid_rescue_distance: float = 0.0,
        rescue_radius: float = 2.5,
        motion_prediction: bool = False,
        kalman: bool = False,
        high_score_threshold: float = 0.7,
        low_score_threshold: float = 0.7,
        low_iou_threshold: float = 0.5,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.appearance_weight = appearance_weight
        self.max_appearance_distance = max_appearance_distance
        self.reid_rescue_distance = reid_rescue_distance
        self.rescue_radius = rescue_radius
        self.motion_prediction = motion_prediction
        self.kalman = kalman
        self.high_score_threshold = high_score_threshold
        self.low_score_threshold = low_score_threshold
        self.low_iou_threshold = low_iou_threshold

        self.tracks: list[Track] = []
        #: Tracks deleted after ``max_age``, kept for offline post-processing.
        self.finished: list[Track] = []
        self._next_id = 1
        self.frame_count = 0

    def _track_boxes(self, tracks: list[Track]) -> np.ndarray:
        use_prediction = self.kalman or self.motion_prediction
        return np.array(
            [t.predicted_box() if use_prediction else t.box for t in tracks], dtype=np.float32
        ).reshape(-1, 4)

    def _cost_matrix(
        self,
        detections: np.ndarray,
        embeddings: np.ndarray | None,
        tracks: list[Track] | None = None,
    ) -> np.ndarray:
        """Blended motion + appearance cost; infeasible pairs get a huge cost."""
        tracks = self.tracks if tracks is None else tracks
        # Compare against where each track should be now, not where it was last
        # seen. A missed frame should not cost the track its identity.
        track_boxes = self._track_boxes(tracks)
        overlap = iou_matrix(track_boxes, detections)
        motion_cost = 1.0 - overlap

        if embeddings is None or self.appearance_weight == 0:
            cost = motion_cost
            appearance = None
        else:
            appearance = np.stack([t.appearance_distance(embeddings) for t in tracks])
            weight = self.appearance_weight
            cost = (1 - weight) * motion_cost + weight * appearance

        poor_overlap = overlap < self.iou_threshold

        if appearance is None:
            forbidden = poor_overlap
        else:
            forbidden = poor_overlap.copy()

            if self.reid_rescue_distance > 0:
                # Treat overlap and appearance as alternative evidence rather
                # than joint requirements, so a confident appearance match can
                # recover a track whose box has gone stale. Both conditions
                # are required for the rescue itself: appearance alone let a
                # track jump across the frame onto a stranger. See
                # docs/RESULTS.md for why this is off by default.
                displacement = centre_distance_matrix(track_boxes, detections)
                rescuable = (appearance <= self.reid_rescue_distance) & (
                    displacement <= self.rescue_radius
                )
                forbidden &= ~rescuable

            # A pair whose appearance is outright wrong is never allowed,
            # however well the boxes happen to line up.
            forbidden |= appearance > self.max_appearance_distance

        cost = np.where(forbidden, 1e5, cost)
        return cost.astype(np.float32)

    def update(
        self,
        detections: np.ndarray,
        embeddings: np.ndarray | None = None,
        scores: np.ndarray | None = None,
    ) -> list[Track]:
        """Advance one frame.

        Args:
            detections: ``(N, 4)`` xyxy boxes for this frame.
            embeddings: ``(N, D)`` unit-norm appearance vectors, or None to
                track on overlap alone.
            scores: ``(N,)`` detector confidences. Without them every box is
                treated as high-confidence, which is the midterm behaviour.

        Returns:
            The confirmed tracks visible in this frame.
        """
        self.frame_count += 1
        detections = np.asarray(detections, dtype=np.float32).reshape(-1, 4)
        if scores is None:
            scores = np.ones(len(detections), dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        for track in self.tracks:
            track.age += 1
            if track.kalman is not None:
                track.kalman.predict()

        high = np.flatnonzero(scores >= self.high_score_threshold)
        low = np.flatnonzero(
            (scores >= self.low_score_threshold) & (scores < self.high_score_threshold)
        )
        unmatched_high = set(high.tolist())
        matched_tracks: set[int] = set()

        # Pass 1: confident detections, overlap and appearance together.
        if self.tracks and len(high):
            high_embeddings = embeddings[high] if embeddings is not None else None
            cost = self._cost_matrix(detections[high], high_embeddings)
            for track_idx, col in _assign(cost):
                if cost[track_idx, col] >= 1e5:
                    continue  # gated out; leave both unmatched
                det_idx = int(high[col])
                embedding = embeddings[det_idx] if embeddings is not None else None
                self.tracks[track_idx].update(
                    detections[det_idx], embedding, self.frame_count, float(scores[det_idx])
                )
                matched_tracks.add(track_idx)
                unmatched_high.discard(det_idx)

        # Pass 2: low-confidence detections may only continue a track that
        # was matched in the previous frame and that pass 1 left unmatched,
        # on overlap alone (ByteTrack's rule). A track that has been lost for
        # a while has a drifting prediction; letting it grab low-score boxes
        # pulls it onto whoever is nearby. Low-score crops are usually
        # occluded, so they never update the appearance gallery.
        remaining = [
            i for i, t in enumerate(self.tracks)
            if i not in matched_tracks and t.time_since_update == 0
        ]
        if remaining and len(low):
            overlap = iou_matrix(self._track_boxes([self.tracks[i] for i in remaining]),
                                 detections[low])
            cost = np.where(overlap >= self.low_iou_threshold, 1.0 - overlap, 1e5)
            for row, col in _assign(cost):
                if cost[row, col] >= 1e5:
                    continue
                track_idx, det_idx = remaining[row], int(low[col])
                self.tracks[track_idx].update(
                    detections[det_idx], None, self.frame_count, float(scores[det_idx])
                )
                matched_tracks.add(track_idx)

        # Every track either matched this frame or missed it -- never both.
        for index, track in enumerate(self.tracks):
            if index in matched_tracks:
                if track.hits >= self.min_hits:
                    track.confirmed = True
            else:
                track.mark_missed()

        for det_idx in sorted(unmatched_high):
            embedding = embeddings[det_idx] if embeddings is not None else None
            self._spawn(detections[det_idx], embedding, float(scores[det_idx]))

        alive = []
        for track in self.tracks:
            if track.time_since_update <= self.max_age:
                alive.append(track)
            elif track.confirmed:
                self.finished.append(track)
        self.tracks = alive
        return [t for t in self.tracks if t.confirmed and t.time_since_update == 0]

    def _spawn(self, box: np.ndarray, embedding: np.ndarray | None, score: float = 1.0) -> Track:
        box = np.asarray(box, dtype=np.float32)
        track = Track(track_id=self._next_id, box=box)
        if self.kalman:
            track.kalman = KalmanBoxFilter(box)
        if embedding is not None:
            track.gallery.append(np.asarray(embedding, dtype=np.float32))
        track.history.append((self.frame_count, track.box.copy()))
        track.observations.append(
            Observation(self.frame_count, box.copy(), score,
                        None if embedding is None else np.asarray(embedding, np.float32))
        )
        # min_hits=1 means report immediately, so confirm on creation.
        track.confirmed = self.min_hits <= 1
        self.tracks.append(track)
        self._next_id += 1
        return track

    def all_confirmed_tracks(self) -> list[Track]:
        """Every track that was ever confirmed, live or finished, by id."""
        tracks = self.finished + [t for t in self.tracks if t.confirmed]
        return sorted(tracks, key=lambda t: t.track_id)

    def reset(self) -> None:
        self.tracks.clear()
        self.finished.clear()
        self._next_id = 1
        self.frame_count = 0


#: The online configuration used for the final results and video, chosen by
#: ``scripts/tune_tracker.py`` on the held-out sequences (docs/RESULTS.md).
#: Compared with the midterm defaults the gates are tight: a detection must
#: overlap the Kalman prediction by 0.6 and look like the track (cosine
#: distance <= 0.2), and a lost track stays matchable for only 5 frames.
#: Anything longer is left to the offline stage. The low-score second pass is
#: implemented but disabled here (low == high threshold): with the fine-tuned
#: detector it lowered both IDF1 and MOTA.
FINAL_CONFIG = dict(
    max_age=5,
    min_hits=3,
    iou_threshold=0.6,
    appearance_weight=0.5,
    max_appearance_distance=0.2,
    kalman=True,
    high_score_threshold=0.7,
    low_score_threshold=0.7,
    low_iou_threshold=0.5,
)
