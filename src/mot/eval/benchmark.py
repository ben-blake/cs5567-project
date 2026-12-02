"""Sequence-level evaluation with the ``motmetrics`` package.

``mot.eval.metrics`` is a readable re-implementation; this module is the
reference used for the final numbers. It follows the MOT16 protocol in two
ways the simple version does not:

* **Distractors are not penalised.** Ground-truth classes 2, 7, 8 and 12
  (person on vehicle, static person, distractor, reflection) are people the
  benchmark does not score. A prediction that lands on one is removed before
  scoring instead of being counted as a false positive.
* **Correspondences persist.** A ground-truth person keeps their previous
  predicted ID while the overlap holds, rather than being re-solved from
  scratch every frame, which is how CLEAR-MOT defines an identity switch.

It also reports IDF1 (Ristani et al., 2016), which scores how long each
person keeps one ID and is the measure closest to the rubric's question.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..data.mot16 import AMBIGUOUS_CLASSES, Sequence, parse_annotations
from ..track.tracker import _assign, iou_matrix

#: A prediction must overlap ground truth by this much to count as a hit.
IOU_THRESHOLD = 0.5


@dataclass
class GroundTruth:
    """Per-frame scored targets and unscored distractors."""

    targets: dict[int, tuple[np.ndarray, list[int], np.ndarray]]  # boxes, ids, visibility
    distractors: dict[int, np.ndarray]


def load_ground_truth(sequence: Sequence, frames: set[int] | None = None) -> GroundTruth:
    annotations = parse_annotations(sequence.root / "gt" / "gt.txt")
    targets: dict[int, list] = {}
    distractors: dict[int, list] = {}
    for a in annotations:
        if frames is not None and a.frame not in frames:
            continue
        if a.is_target:
            targets.setdefault(a.frame, []).append(a)
        elif a.class_id in AMBIGUOUS_CLASSES:
            distractors.setdefault(a.frame, []).append(a.box.as_xyxy())
    return GroundTruth(
        targets={
            f: (
                np.array([a.box.as_xyxy() for a in anns], dtype=np.float32),
                [a.track_id for a in anns],
                np.array([a.visibility for a in anns], dtype=np.float32),
            )
            for f, anns in targets.items()
        },
        distractors={f: np.array(b, dtype=np.float32) for f, b in distractors.items()},
    )


def drop_distractor_hits(
    gt_boxes: np.ndarray, distractor_boxes: np.ndarray, pred_boxes: np.ndarray
) -> np.ndarray:
    """Indices of predictions to keep after removing those on distractors.

    Predictions are matched jointly against targets and distractors; any
    matched to a distractor is dropped, as in the MOT16 development kit.
    """
    keep = np.ones(len(pred_boxes), dtype=bool)
    if len(distractor_boxes) == 0 or len(pred_boxes) == 0:
        return np.flatnonzero(keep)
    everyone = np.concatenate([gt_boxes.reshape(-1, 4), distractor_boxes.reshape(-1, 4)])
    overlap = iou_matrix(everyone, pred_boxes)
    for row, col in _assign(1.0 - overlap):
        if row >= len(gt_boxes) and overlap[row, col] >= IOU_THRESHOLD:
            keep[col] = False
    return np.flatnonzero(keep)


@dataclass
class TargetReport:
    """How well one ground-truth person is followed by one predicted ID."""

    gt_id: int
    gt_frames: int
    visible_frames: int          # frames with visibility >= 0.25
    best_pred_id: int | None
    covered_frames: int          # frames the best ID is on this person
    covered_visible: int
    pred_ids_used: int           # distinct predicted IDs ever on this person
    switches: int
    #: Frames where the best ID is on someone else: the merge failure mode.
    foreign_frames: int

    @property
    def coverage(self) -> float:
        return self.covered_frames / self.gt_frames if self.gt_frames else 0.0

    @property
    def visible_coverage(self) -> float:
        return self.covered_visible / self.visible_frames if self.visible_frames else 0.0


@dataclass
class SequenceReport:
    sequence: str
    frames: int
    mota: float
    motp: float          # mean IoU of matched pairs
    idf1: float
    precision: float
    recall: float
    false_positives: int
    misses: int
    id_switches: int
    mostly_tracked: int
    mostly_lost: int
    gt_ids: int
    pred_ids: int
    targets: list[TargetReport]
    #: Predicted IDs matched for 30+ frames, and how many of those spend more
    #: than 10% of their matched frames on a second person (a merge).
    long_tracks: int = 0
    impure_tracks: int = 0

    def summary(self) -> dict:
        data = asdict(self)
        data.pop("targets")
        return data


def evaluate(
    sequence: Sequence,
    predictions: dict[int, tuple[np.ndarray, list[int]]],
    frames: list[int],
) -> SequenceReport:
    """Score ``frame -> (boxes, ids)`` predictions over ``frames``."""
    import motmetrics as mm

    gt = load_ground_truth(sequence, set(frames))
    accumulator = mm.MOTAccumulator(auto_id=False)
    visibility: dict[tuple[int, int], float] = {}
    pred_ids_seen: set[int] = set()

    for frame in frames:
        gt_boxes, gt_ids, vis = gt.targets.get(
            frame, (np.zeros((0, 4), np.float32), [], np.zeros(0))
        )
        for gid, v in zip(gt_ids, vis, strict=True):
            visibility[(frame, gid)] = float(v)
        pred_boxes, pred_ids = predictions.get(frame, (np.zeros((0, 4), np.float32), []))
        pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
        keep = drop_distractor_hits(gt_boxes, gt.distractors.get(frame, np.zeros((0, 4))),
                                    pred_boxes)
        pred_boxes = pred_boxes[keep]
        pred_ids = [pred_ids[i] for i in keep]
        pred_ids_seen.update(pred_ids)

        distance = 1.0 - iou_matrix(gt_boxes, pred_boxes)
        distance = np.where(distance > 1.0 - IOU_THRESHOLD, np.nan, distance)
        accumulator.update(gt_ids, pred_ids, distance, frameid=frame)

    host = mm.metrics.create()
    names = ["mota", "motp", "idf1", "precision", "recall", "num_false_positives",
             "num_misses", "num_switches", "mostly_tracked", "mostly_lost",
             "num_unique_objects"]
    row = host.compute(accumulator, metrics=names, name=sequence.name).iloc[0]

    return SequenceReport(
        sequence=sequence.name,
        frames=len(frames),
        mota=float(row["mota"]),
        motp=float(1.0 - row["motp"]),
        idf1=float(row["idf1"]),
        precision=float(row["precision"]),
        recall=float(row["recall"]),
        false_positives=int(row["num_false_positives"]),
        misses=int(row["num_misses"]),
        id_switches=int(row["num_switches"]),
        mostly_tracked=int(row["mostly_tracked"]),
        mostly_lost=int(row["mostly_lost"]),
        gt_ids=int(row["num_unique_objects"]),
        pred_ids=len(pred_ids_seen),
        targets=_target_reports(accumulator.mot_events, visibility),
        **_track_purity(accumulator.mot_events),
    )


def _track_purity(events, min_frames: int = 30, purity: float = 0.9) -> dict[str, int]:
    """Count predicted IDs that are shared between people."""
    matched = events[events["Type"].isin(["MATCH", "SWITCH"])]
    counts = matched.groupby(["HId", "OId"]).size()
    long_tracks = impure = 0
    for _, per_person in counts.groupby(level=0):
        total = int(per_person.sum())
        if total < min_frames:
            continue
        long_tracks += 1
        impure += int(per_person.max()) / total < purity
    return {"long_tracks": long_tracks, "impure_tracks": int(impure)}


def tracklet_people(
    sequence: Sequence, tracklets, span: int = 10
) -> dict[int, tuple[int | None, int | None]]:
    """The ground-truth person at the start and at the end of each tracklet.

    Taken as the majority over the first and last ``span`` matched frames. A
    tracklet's two ends can differ when the online tracker let it hop between
    people, which is why a link is judged on the ends it actually joins rather
    than on each tracklet's overall majority.
    """
    wanted = {int(f) for t in tracklets for f in t.frames}
    gt = load_ground_truth(sequence, wanted)
    result = {}
    for tracklet in tracklets:
        people = [_person_at(gt, int(f), b)
                  for f, b in zip(tracklet.frames, tracklet.boxes, strict=True)]
        result[tracklet.track_id] = (_majority(people[:span]), _majority(people[-span:]))
    return result


def _person_at(gt: GroundTruth, frame: int, box: np.ndarray) -> int | None:
    """The scored person ``box`` lands on in ``frame``, or None.

    The best-overlapping target counts only at ``IOU_THRESHOLD`` or above, the
    same bar a prediction must clear to be a hit.
    """
    gt_boxes, gt_ids, _ = gt.targets.get(frame, (np.zeros((0, 4), np.float32), [], None))
    if len(gt_boxes) == 0:
        return None
    overlap = iou_matrix(np.asarray(box, dtype=np.float32).reshape(1, 4), gt_boxes)[0]
    best = int(overlap.argmax())
    return gt_ids[best] if overlap[best] >= IOU_THRESHOLD else None


def _majority(people: list[int | None]) -> int | None:
    """Most frequent known person, ignoring frames on nobody."""
    known = [p for p in people if p is not None]
    return max(set(known), key=known.count) if known else None


#: Gap-length bins, in frames, for the interpolation breakdown.
GAP_BINS = ((1, 10), (11, 20), (21, 40), (41, 10_000))


def _run_lengths(track_rows: list) -> dict[int, int]:
    """For each interpolated row's frame, the length of its interpolated stretch."""
    lengths: dict[int, int] = {}
    run: list[int] = []
    for row in sorted(track_rows, key=lambda r: r.frame) + [None]:
        if row is not None and row.interpolated:
            run.append(int(row.frame))
            continue
        for frame in run:
            lengths[frame] = len(run)
        run = []
    return lengths


@dataclass
class InterpolationEvidence:
    """Per-row measurements behind :func:`interpolation_accuracy`.

    Raw values rather than rates, so that sequences can be pooled by
    concatenation: a pooled rate is then weighted by rows, as it should be,
    not averaged over sequences of very different lengths.
    """

    interpolated: int = 0            # interpolated rows seen
    no_person: int = 0               # ... on tracks that follow nobody scored
    person_absent: int = 0           # ... where the track's person is not a scored target
    #: IoU with the track's person, and that person's GT visibility, for every
    #: interpolated row that could be judged.
    ious: list[float] = field(default_factory=list)
    visibility: list[float] = field(default_factory=list)
    #: Length of the interpolated stretch each judged row belongs to, aligned
    #: with ``ious``: a straight line is a better guess across 5 frames than 40.
    gap_lengths: list[int] = field(default_factory=list)
    #: IoU with the track's person for the detected rows of the same tracks.
    detected_ious: list[float] = field(default_factory=list)

    @classmethod
    def pooled(cls, parts: list[InterpolationEvidence]) -> InterpolationEvidence:
        return cls(
            interpolated=sum(p.interpolated for p in parts),
            no_person=sum(p.no_person for p in parts),
            person_absent=sum(p.person_absent for p in parts),
            ious=[v for p in parts for v in p.ious],
            visibility=[v for p in parts for v in p.visibility],
            gap_lengths=[v for p in parts for v in p.gap_lengths],
            detected_ious=[v for p in parts for v in p.detected_ious],
        )

    def summary(self) -> dict:
        """Counts, rates and means. A rate or mean over no rows is None, not 0,
        so that a sequence with nothing to judge does not read as a failure."""

        def mean(values: list[float]) -> float | None:
            return float(np.mean(values)) if values else None

        def hit_rate(values: list[float]) -> float | None:
            return sum(v >= IOU_THRESHOLD for v in values) / len(values) if values else None

        return {
            "interpolated": self.interpolated,
            "judged": len(self.ious),
            "hits": int(sum(v >= IOU_THRESHOLD for v in self.ious)),
            "hit_rate": hit_rate(self.ious),
            "mean_iou": mean(self.ious),
            "median_iou": float(np.median(self.ious)) if self.ious else None,
            "mean_visibility": mean(self.visibility),
            "no_person": self.no_person,
            "person_absent": self.person_absent,
            "detected_judged": len(self.detected_ious),
            "detected_hit_rate": hit_rate(self.detected_ious),
            "detected_mean_iou": mean(self.detected_ious),
            "by_gap": {
                f"{low}-{high}": {
                    "judged": len(picked),
                    "hit_rate": hit_rate(picked),
                    "mean_iou": mean(picked),
                }
                for low, high in GAP_BINS
                for picked in [[v for v, g in zip(self.ious, self.gap_lengths, strict=True)
                                if low <= g <= high]]
            },
        }


def interpolation_evidence(
    sequence: Sequence, rows, frames: list[int]
) -> InterpolationEvidence:
    """Score every interpolated row against the person its track follows.

    See :func:`interpolation_accuracy`; this keeps the per-row values so that
    several sequences can be pooled.
    """
    wanted = {int(f) for f in frames}
    gt = load_ground_truth(sequence, wanted)

    def truth(frame: int, person: int) -> tuple[np.ndarray, float] | None:
        gt_boxes, gt_ids, vis = gt.targets.get(
            frame, (np.zeros((0, 4), np.float32), [], np.zeros(0, np.float32))
        )
        if person not in gt_ids:
            return None
        index = gt_ids.index(person)
        return gt_boxes[index], float(vis[index])

    def overlap(box: np.ndarray, gt_box: np.ndarray) -> float:
        return float(iou_matrix(np.asarray(box, dtype=np.float32).reshape(1, 4),
                                gt_box.reshape(1, 4))[0, 0])

    by_track: dict[int, list] = {}
    for row in rows:
        if int(row.frame) in wanted:
            by_track.setdefault(row.track_id, []).append(row)

    evidence = InterpolationEvidence()
    for track_rows in by_track.values():
        detected = [r for r in track_rows if not r.interpolated]
        estimated = [r for r in track_rows if r.interpolated]
        if not estimated:
            continue
        evidence.interpolated += len(estimated)
        person = _majority([_person_at(gt, int(r.frame), r.box) for r in detected])
        if person is None:
            evidence.no_person += len(estimated)
            continue
        runs = _run_lengths(track_rows)
        for row in estimated:
            found = truth(int(row.frame), person)
            if found is None:
                evidence.person_absent += 1
                continue
            evidence.ious.append(overlap(row.box, found[0]))
            evidence.visibility.append(found[1])
            evidence.gap_lengths.append(runs[int(row.frame)])
        for row in detected:
            found = truth(int(row.frame), person)
            if found is not None:
                evidence.detected_ious.append(overlap(row.box, found[0]))
    return evidence


def interpolation_accuracy(sequence: Sequence, rows, frames: list[int]) -> dict:
    """How often an interpolated box is on the person its track follows.

    An interpolated box is an estimate: a straight line drawn between the
    detections either side of a gap, through frames where the detector saw
    nobody (usually because the person was occluded). It is drawn dashed in
    the final video, but a dashed box is still a claim about where the target
    is, so this checks the claim against ground truth.

    Each track's person is the majority ground-truth id over its *detected*
    rows -- a row is on a person when it overlaps their box by
    ``IOU_THRESHOLD`` -- so the estimate is judged against who the track was
    actually following, not against whoever happens to be nearest. An
    interpolated row is a hit when it overlaps that person's box in its frame
    by ``IOU_THRESHOLD``. Rows that cannot be judged are counted, not
    dropped: ``no_person`` when the track follows nobody the benchmark scores,
    ``person_absent`` when its person is not annotated as a scored target in
    that frame.

    ``mean_visibility`` is the person's annotated visibility over the judged
    rows: low values confirm the gaps really are occlusions. The
    ``detected_*`` keys score the detected rows of the same tracks the same
    way, as the reference an estimate can at best match. Only rows whose
    frame is in ``frames`` are considered.
    """
    return interpolation_evidence(sequence, rows, frames).summary()


def link_precision(sequence: Sequence, tracklets, links) -> dict[str, int]:
    """Check every stitch against ground truth.

    A link is correct when the person at the end of the earlier tracklet is
    the person at the start of the later one, wrong when they differ, and
    unknown when either end is on nobody the benchmark scores (a distractor
    or a false positive).
    """
    people = tracklet_people(sequence, tracklets)
    outcome = {"correct": 0, "wrong": 0, "unknown": 0}
    for link in links:
        a = people.get(link.earlier, (None, None))[1]
        b = people.get(link.later, (None, None))[0]
        if a is None or b is None:
            outcome["unknown"] += 1
        else:
            outcome["correct" if a == b else "wrong"] += 1
    return outcome


def _target_reports(events, visibility: dict[tuple[int, int], float]) -> list[TargetReport]:
    """Per-person coverage from the motmetrics event log."""
    matched = events[events["Type"].isin(["MATCH", "SWITCH"])]
    switches = events[events["Type"] == "SWITCH"].groupby("OId").size().to_dict()

    gt_frames: dict[int, int] = {}
    visible: dict[int, int] = {}
    for (_, gid), v in visibility.items():
        gt_frames[gid] = gt_frames.get(gid, 0) + 1
        visible[gid] = visible.get(gid, 0) + (v >= 0.25)

    pairs: dict[int, dict[int, list[int]]] = {}
    for (frame, _), event in matched.iterrows():
        pairs.setdefault(int(event["OId"]), {}).setdefault(int(event["HId"]), []).append(
            int(frame)
        )
    on_person: dict[int, dict[int, int]] = {}
    for gid, by_pred in pairs.items():
        for pid, fr in by_pred.items():
            on_person.setdefault(pid, {})[gid] = len(fr)

    reports = []
    for gid, total in gt_frames.items():
        by_pred = pairs.get(gid, {})
        if by_pred:
            best, fr = max(by_pred.items(), key=lambda kv: len(kv[1]))
            covered_visible = sum(visibility.get((f, gid), 0) >= 0.25 for f in fr)
            foreign = sum(n for other, n in on_person[best].items() if other != gid)
        else:
            best, fr, covered_visible, foreign = None, [], 0, 0
        reports.append(
            TargetReport(
                gt_id=gid, gt_frames=total, visible_frames=visible[gid], best_pred_id=best,
                covered_frames=len(fr), covered_visible=covered_visible,
                pred_ids_used=len(by_pred), switches=int(switches.get(gid, 0)),
                foreign_frames=foreign,
            )
        )
    return sorted(reports, key=lambda r: -r.coverage)


def detection_quality(
    sequence: Sequence,
    boxes_by_frame: dict[int, np.ndarray],
    frames: list[int],
) -> dict[str, float]:
    """Precision and recall of raw detections, distractors excluded."""
    gt = load_ground_truth(sequence, set(frames))
    tp = fp = fn = 0
    for frame in frames:
        gt_boxes = gt.targets.get(frame, (np.zeros((0, 4), np.float32), [], None))[0]
        pred = np.asarray(boxes_by_frame.get(frame, np.zeros((0, 4))), np.float32).reshape(-1, 4)
        pred = pred[drop_distractor_hits(gt_boxes, gt.distractors.get(frame, np.zeros((0, 4))),
                                         pred)]
        overlap = iou_matrix(gt_boxes, pred)
        hits = 0
        if overlap.size:
            hits = sum(overlap[r, c] >= IOU_THRESHOLD for r, c in _assign(1.0 - overlap))
        tp, fp, fn = tp + hits, fp + len(pred) - hits, fn + len(gt_boxes) - hits
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "tp": tp, "fp": fp, "fn": fn,
    }
