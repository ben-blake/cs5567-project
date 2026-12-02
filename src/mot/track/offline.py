"""Offline post-processing: link broken tracklets, fill short gaps.

The course frames this project as *offline* tracking -- the whole video is
available before any output is due -- and that changes what is safe to do.
An online tracker deciding whether a reappearing person is someone it lost
must decide immediately, with only the past to go on. That is the decision
that went wrong at the midterm, when eager re-acquisition merged strangers.

Offline, both ends of a gap are known. A tracklet that ends and another that
starts shortly after can be compared as wholes: the appearance of the last
few confident frames of one against the first few of the other, and whether
the second starts where the first was heading. Only when both agree are they
joined. Gaps inside a joined track are then filled by linear interpolation,
which is what keeps a box on a person through a short occlusion.

Interpolated boxes are estimates, not detections, and are flagged as such so
that they can be drawn differently and counted separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tracker import Track, _assign


@dataclass
class Tracklet:
    """One track's matched frames, in frame order."""

    track_id: int
    frames: np.ndarray                 # (N,) int
    boxes: np.ndarray                  # (N, 4) xyxy
    scores: np.ndarray                 # (N,)
    embeddings: list[np.ndarray | None] = field(default_factory=list)

    @property
    def start(self) -> int:
        return int(self.frames[0])

    @property
    def end(self) -> int:
        return int(self.frames[-1])

    def __len__(self) -> int:
        return len(self.frames)

    def appearance(self, which: str, count: int = 10) -> np.ndarray | None:
        """Mean unit embedding of the first (``head``) or last (``tail``)
        ``count`` confident frames, or of all of them (``whole``)."""
        known = [e for e in self.embeddings if e is not None]
        if not known:
            return None
        chosen = {"head": known[:count], "tail": known[-count:]}.get(which, known)
        mean = np.mean(chosen, axis=0)
        return mean / max(float(np.linalg.norm(mean)), 1e-9)

    def velocity(self, which: str, span: int = 10) -> np.ndarray:
        """Centre velocity in pixels per frame over the first or last ``span`` frames."""
        if len(self) < 2:
            return np.zeros(2)
        index = slice(-span, None) if which == "tail" else slice(0, span)
        frames, boxes = self.frames[index], self.boxes[index]
        if frames[-1] == frames[0]:
            return np.zeros(2)
        centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
        return (centres[-1] - centres[0]) / float(frames[-1] - frames[0])


def tracklets_from_tracks(tracks: list[Track]) -> list[Tracklet]:
    """Convert tracker output (every confirmed track) into tracklets."""
    tracklets = []
    for track in tracks:
        observations = sorted(track.observations, key=lambda o: o.frame)
        if not observations:
            continue
        tracklets.append(
            Tracklet(
                track_id=track.track_id,
                frames=np.array([o.frame for o in observations], dtype=np.int32),
                boxes=np.stack([o.box for o in observations]).astype(np.float32),
                scores=np.array([o.score for o in observations], dtype=np.float32),
                embeddings=[o.embedding for o in observations],
            )
        )
    return tracklets


def _centre(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


@dataclass
class StitchConfig:
    """Gates for joining two tracklets. All must pass."""

    max_gap: int = 60                   # frames between end of one and start of next
    max_appearance_distance: float = 0.25   # cosine distance between end/start appearance
    #: Allowed centre error, in units of the earlier tracklet's box height:
    #: ``base + per_frame * gap`` around the constant-velocity prediction.
    position_base: float = 0.5
    position_per_frame: float = 0.05
    max_height_ratio: float = 1.5      # boxes may not change size abruptly
    #: Uniqueness test, as in feature matching: drop a candidate link when
    #: either tracklet has another candidate within this much appearance
    #: distance of it. An ambiguous reappearance -- two people who both fit --
    #: is exactly where a merge comes from. 0 disables the test.
    ambiguity_margin: float = 0.0
    #: "greedy" accepts candidates cheapest first; "hungarian" picks the set
    #: of links with the lowest total appearance distance.
    assignment: str = "greedy"

    def __post_init__(self) -> None:
        if self.assignment not in ("greedy", "hungarian"):
            raise ValueError(f"unknown assignment {self.assignment!r}")


@dataclass
class StitchLink:
    """One accepted join, recorded for the report."""

    earlier: int
    later: int
    gap: int
    appearance_distance: float
    position_error: float


def stitch(
    tracklets: list[Tracklet], config: StitchConfig | None = None
) -> tuple[list[Tracklet], list[StitchLink]]:
    """Join tracklets that are the same person across a gap.

    Candidates are scored by appearance distance and accepted greedily,
    cheapest first, so each tracklet gains at most one predecessor and one
    successor. A chain keeps the id of its first tracklet.
    """
    config = config or StitchConfig()
    by_id = {t.track_id: t for t in tracklets}
    candidates = []

    for a in tracklets:
        tail = a.appearance("tail")
        if tail is None:
            continue
        velocity = a.velocity("tail")
        height = float(a.boxes[-1, 3] - a.boxes[-1, 1])
        for b in tracklets:
            gap = b.start - a.end
            if b is a or gap <= 0 or gap > config.max_gap:
                continue
            head = b.appearance("head")
            if head is None:
                continue
            # Both views must agree. The frames either side of the gap are the
            # most recent evidence, but a track often ends *because* someone
            # stepped in front, so its last crops are partly of that person;
            # the whole-tracklet mean is steadier.
            distance = max(float(1.0 - tail @ head),
                           float(1.0 - a.appearance("whole") @ b.appearance("whole")))
            if distance > config.max_appearance_distance:
                continue

            predicted = _centre(a.boxes[-1]) + velocity * gap
            error = float(np.linalg.norm(_centre(b.boxes[0]) - predicted)) / max(height, 1.0)
            if error > config.position_base + config.position_per_frame * gap:
                continue

            height_b = float(b.boxes[0, 3] - b.boxes[0, 1])
            ratio = max(height, height_b) / max(min(height, height_b), 1.0)
            if ratio > config.max_height_ratio:
                continue

            candidates.append((distance, a.track_id, b.track_id, gap, error))

    if config.ambiguity_margin > 0:
        candidates = _unambiguous(candidates, config.ambiguity_margin)
    if config.assignment == "hungarian":
        candidates = _optimal(candidates)

    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    links = []
    for distance, a_id, b_id, gap, error in sorted(candidates):
        if a_id in successor or b_id in predecessor:
            continue
        # Links only run forward in time (b starts after a ends), so chains
        # are linear and never claim the same frame twice.
        successor[a_id] = b_id
        predecessor[b_id] = a_id
        links.append(StitchLink(a_id, b_id, gap, distance, error))

    merged = []
    for tracklet in sorted(tracklets, key=lambda t: t.start):
        if tracklet.track_id in predecessor:
            continue  # absorbed into an earlier chain
        parts = [tracklet]
        while parts[-1].track_id in successor:
            parts.append(by_id[successor[parts[-1].track_id]])
        merged.append(
            Tracklet(
                track_id=tracklet.track_id,
                frames=np.concatenate([p.frames for p in parts]),
                boxes=np.concatenate([p.boxes for p in parts]),
                scores=np.concatenate([p.scores for p in parts]),
                embeddings=[e for p in parts for e in p.embeddings],
            )
        )
    return merged, links


def _unambiguous(candidates: list[tuple], margin: float) -> list[tuple]:
    """Keep a candidate only if it beats every rival for both tracklets by ``margin``.

    A rival is another candidate sharing the earlier tracklet (a different
    possible continuation) or the later one (a different possible origin).
    """
    kept = []
    for candidate in candidates:
        distance, a_id, b_id = candidate[:3]
        rivals = [c[0] for c in candidates
                  if c is not candidate and (c[1] == a_id or c[2] == b_id)]
        if all(r >= distance + margin for r in rivals):
            kept.append(candidate)
    return kept


def _optimal(candidates: list[tuple]) -> list[tuple]:
    """The one-to-one subset of candidates with the lowest total distance."""
    if not candidates:
        return []
    earlier = sorted({c[1] for c in candidates})
    later = sorted({c[2] for c in candidates})
    row, col = {a: i for i, a in enumerate(earlier)}, {b: j for j, b in enumerate(later)}
    cost = np.full((len(earlier), len(later)), 1e5, dtype=np.float64)
    by_pair = {}
    for c in candidates:
        cost[row[c[1]], col[c[2]]] = c[0]
        by_pair[(row[c[1]], col[c[2]])] = c
    return [by_pair[(i, j)] for i, j in _assign(cost) if (i, j) in by_pair]


@dataclass
class TrackRow:
    """One output box: a detection, or an interpolated estimate."""

    frame: int
    track_id: int
    box: np.ndarray
    score: float
    interpolated: bool


def interpolate(tracklet: Tracklet, max_gap: int = 60) -> list[TrackRow]:
    """Every frame of a tracklet, with gaps up to ``max_gap`` filled linearly."""
    rows = [
        TrackRow(int(f), tracklet.track_id, b, float(s), False)
        for f, b, s in zip(tracklet.frames, tracklet.boxes, tracklet.scores, strict=True)
    ]
    filled = []
    for current, following in zip(rows, rows[1:], strict=False):
        filled.append(current)
        gap = following.frame - current.frame
        if 1 < gap <= max_gap + 1:
            for step in range(1, gap):
                t = step / gap
                box = (1 - t) * current.box + t * following.box
                filled.append(
                    TrackRow(current.frame + step, tracklet.track_id, box.astype(np.float32),
                             0.0, True)
                )
    if rows:
        filled.append(rows[-1])
    return filled


def postprocess(
    tracks: list[Track],
    stitch_config: StitchConfig | None = None,
    max_interpolation_gap: int = 60,
    min_length: int = 0,
    enable_stitch: bool = True,
) -> tuple[list[TrackRow], list[StitchLink]]:
    """Tracker output -> stitched, gap-filled rows, plus the links made."""
    tracklets = tracklets_from_tracks(tracks)
    links: list[StitchLink] = []
    if enable_stitch:
        tracklets, links = stitch(tracklets, stitch_config)
    rows = []
    for tracklet in tracklets:
        if len(tracklet) < min_length:
            continue
        rows.extend(interpolate(tracklet, max_interpolation_gap))
    rows.sort(key=lambda r: (r.frame, r.track_id))
    return rows, links
