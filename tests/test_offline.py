"""Kalman motion, low-score association, and the offline stage."""

import numpy as np

from mot.track.offline import StitchConfig, Tracklet, interpolate, stitch
from mot.track.tracker import KalmanBoxFilter, Tracker


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def walking(frame, x0=100.0, speed=8.0):
    x = x0 + speed * frame
    return np.array([[x, 100, x + 50, 250]], dtype=np.float32)


class TestKalman:
    def test_prediction_follows_constant_velocity(self):
        kf = KalmanBoxFilter(walking(0)[0])
        for frame in range(1, 15):
            kf.predict()
            kf.update(walking(frame)[0])
        kf.predict()
        predicted = kf.box
        assert abs(predicted[0] - walking(15)[0, 0]) < 3.0

    def test_kalman_track_survives_a_gap_while_moving(self):
        # Without motion the box goes stale and the person returns as a new ID
        # (the midterm bug). With the Kalman filter the prediction keeps up.
        tracker = Tracker(min_hits=1, appearance_weight=0.0, kalman=True)
        for frame in range(10):
            tracker.update(walking(frame))
        for _ in range(8):
            tracker.update(np.zeros((0, 4), dtype=np.float32))
        out = tracker.update(walking(18))
        assert [t.track_id for t in out] == [1]


class TestLowScorePass:
    def test_low_score_box_continues_but_never_starts_a_track(self):
        tracker = Tracker(min_hits=1, appearance_weight=0.0, kalman=True,
                          high_score_threshold=0.7, low_score_threshold=0.3)
        tracker.update(walking(0), scores=np.array([0.9]))
        # Partly occluded: the detector is unsure, but the box is where we expect.
        out = tracker.update(walking(1), scores=np.array([0.4]))
        assert [t.track_id for t in out] == [1]

        fresh = Tracker(min_hits=1, appearance_weight=0.0,
                        high_score_threshold=0.7, low_score_threshold=0.3)
        assert fresh.update(walking(0), scores=np.array([0.4])) == []

    def test_low_score_boxes_do_not_update_appearance(self):
        tracker = Tracker(min_hits=1, appearance_weight=0.5, kalman=True,
                          high_score_threshold=0.7, low_score_threshold=0.3)
        tracker.update(walking(0), np.stack([unit([1, 0, 0])]), np.array([0.9]))
        tracker.update(walking(1), np.stack([unit([0, 1, 0])]), np.array([0.4]))
        assert len(tracker.tracks[0].gallery) == 1

    def test_without_scores_behaves_as_before(self):
        tracker = Tracker(min_hits=1, appearance_weight=0.0)
        assert len(tracker.update(walking(0))) == 1


def tracklet(track_id, frames, x0, emb, speed=4.0):
    frames = np.asarray(frames, dtype=np.int32)
    boxes = np.stack([walking(f, x0=x0, speed=speed)[0] for f in frames])
    return Tracklet(track_id, frames, boxes, np.ones(len(frames), np.float32),
                    [unit(emb)] * len(frames))


class TestStitch:
    def test_joins_same_person_across_gap(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(35, 60), 100, [1, 0.05, 0])
        merged, links = stitch([a, b])
        assert len(merged) == 1 and merged[0].track_id == 1
        assert links[0].gap == 16  # frames 19 -> 35

    def test_refuses_different_appearance(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(35, 60), 100, [0, 1, 0])
        merged, _ = stitch([a, b])
        assert len(merged) == 2

    def test_refuses_implausible_position(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(25, 60), 1500, [1, 0, 0])   # same look, far away
        merged, _ = stitch([a, b])
        assert len(merged) == 2

    def test_refuses_gap_beyond_limit(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(200, 220), 100, [1, 0, 0])
        merged, _ = stitch([a, b], StitchConfig(max_gap=60))
        assert len(merged) == 2

    def test_each_tracklet_gets_one_successor(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(30, 50), 100, [1, 0, 0])
        c = tracklet(3, range(30, 50), 100, [1, 0.01, 0])  # competing for a
        merged, links = stitch([a, b, c])
        assert len(links) == 1 and len(merged) == 2


class TestInterpolate:
    def test_fills_short_gap_and_flags_it(self):
        t = tracklet(1, [0, 1, 2, 6, 7], 100, [1, 0, 0])
        rows = interpolate(t, max_gap=10)
        assert [r.frame for r in rows] == list(range(8))
        assert [r.interpolated for r in rows] == [False] * 3 + [True] * 3 + [False] * 2
        # Linear between the endpoints.
        np.testing.assert_allclose(rows[4].box, (t.boxes[2] + t.boxes[3]) / 2, atol=1e-4)

    def test_leaves_long_gap_open(self):
        t = tracklet(1, [0, 1, 100], 100, [1, 0, 0])
        rows = interpolate(t, max_gap=10)
        assert [r.frame for r in rows] == [0, 1, 100]


def test_lost_track_cannot_take_low_score_box():
    """Only tracks matched last frame take low-score boxes (ByteTrack)."""
    tracker = Tracker(min_hits=1, appearance_weight=0.0, kalman=True,
                      high_score_threshold=0.7, low_score_threshold=0.3)
    tracker.update(walking(0), scores=np.array([0.9]))
    tracker.update(np.zeros((0, 4), np.float32))           # lost for a frame
    assert tracker.update(walking(2), scores=np.array([0.4])) == []


def test_stitch_needs_whole_tracklet_agreement():
    """Matching end frames are not enough if the tracklets differ overall."""
    a = tracklet(1, range(0, 30), 100, [1, 0, 0])
    b = tracklet(2, range(40, 70), 100, [0, 1, 0])
    # b's first ten frames look like a (say, a shared occluder), the rest do not.
    b.embeddings[:10] = [unit([1, 0, 0])] * 10
    merged, _ = stitch([a, b])
    assert len(merged) == 2


class TestStitchSafeguards:
    def test_defaults_are_greedy_without_margin(self):
        config = StitchConfig()
        assert config.ambiguity_margin == 0.0 and config.assignment == "greedy"

    def test_unknown_assignment_is_rejected(self):
        import pytest

        with pytest.raises(ValueError):
            StitchConfig(assignment="random")

    def test_ambiguity_margin_drops_a_near_tie(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(30, 50), 100, [1, 0.10, 0])      # distance ~0.005
        c = tracklet(3, range(30, 50), 100, [1, 0.12, 0])      # distance ~0.007
        _, links = stitch([a, b, c], StitchConfig(ambiguity_margin=0.02))
        assert links == []
        _, links = stitch([a, b, c])                             # no margin: greedy links a-b
        assert [(k.earlier, k.later) for k in links] == [(1, 2)]

    def test_ambiguity_margin_keeps_a_clear_winner(self):
        a = tracklet(1, range(0, 20), 100, [1, 0, 0])
        b = tracklet(2, range(30, 50), 100, [1, 0.05, 0])      # distance ~0.001
        c = tracklet(3, range(30, 50), 100, [1, 0.5, 0])       # distance ~0.106
        _, links = stitch([a, b, c], StitchConfig(ambiguity_margin=0.02))
        assert [(k.earlier, k.later) for k in links] == [(1, 2)]

    def test_hungarian_minimises_total_distance(self):
        from mot.track.offline import _optimal

        # Greedy takes the cheapest pair first (1-3, 0.10), forcing 2-4 (0.30):
        # total 0.40. The optimal pairing is 1-4 + 2-3: total 0.23.
        candidates = [(0.10, 1, 3, 5, 0.0), (0.11, 1, 4, 5, 0.0),
                      (0.12, 2, 3, 5, 0.0), (0.30, 2, 4, 5, 0.0)]
        chosen = sorted((c[1], c[2]) for c in _optimal(candidates))
        assert chosen == [(1, 4), (2, 3)]
