import numpy as np
import pytest

from deface.tracking import FaceTracker


def det(x, y, size=40, score=0.9):
    return [x, y, x + size, y + size, score]


def run(tracker, frames):
    """Push a list of per-frame detection lists, return final dets per frame index."""
    out = {}
    for dets in frames:
        for idx, final in tracker.update(np.array(dets, dtype=np.float32).reshape(-1, 5)):
            out[idx] = final
    for idx, final in tracker.flush():
        out[idx] = final
    assert sorted(out) == list(range(len(frames)))
    return out


def test_frames_released_in_order_with_delay():
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    released = []
    for i in range(5):
        released += [idx for idx, _ in tracker.update(np.array([det(10 * i, 0)]))]
    # Frames are delayed by max_gap frames
    assert released == [0, 1]
    assert [idx for idx, _ in tracker.flush()] == [2, 3, 4]


def test_gap_is_interpolated():
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    out = run(tracker, [[det(0, 0)], [], [det(20, 10)]])
    assert len(out[1]) == 1
    np.testing.assert_allclose(out[1][0][:4], [10, 5, 50, 45])


def test_gap_longer_than_max_gap_is_not_interpolated():
    tracker = FaceTracker(threshold=0.2, max_gap=1)
    out = run(tracker, [[det(0, 0)], [], [], [det(0, 0)]])
    # Frame 1 is held (within max_gap after the last detection), frame 2 is not covered
    assert len(out[1]) == 1
    assert len(out[2]) == 0


def test_last_box_is_held_when_face_disappears():
    tracker = FaceTracker(threshold=0.2, max_gap=2)
    out = run(tracker, [[det(0, 0)], [], [], [], []])
    assert [len(out[i]) for i in range(5)] == [1, 1, 1, 0, 0]
    np.testing.assert_allclose(out[2][0][:4], [0, 0, 40, 40])


def test_distant_detection_is_not_matched():
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    # Face jumps far away: this must be a different face, so frame 1 should not be
    # filled with a box between the two positions.
    out = run(tracker, [[det(0, 0)], [], [det(500, 500)]])
    assert len(out[1]) == 1  # only the held box of the first face
    np.testing.assert_allclose(out[1][0][:4], [0, 0, 40, 40])
    assert len(tracker.tracks) == 0


def test_two_faces_keep_separate_tracks():
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    out = run(tracker, [
        [det(0, 0), det(200, 0)],
        [det(200, 0)],
        [det(4, 0), det(200, 0)],
    ])
    boxes = sorted(out[1][:, 0].tolist())
    np.testing.assert_allclose(boxes, [2, 200])


def test_low_confidence_detection_continues_track_only():
    tracker = FaceTracker(threshold=0.5, max_gap=0)
    out = run(tracker, [
        [det(0, 0, score=0.9)],
        [det(2, 0, score=0.3), det(300, 300, score=0.3)],
    ])
    # The weak detection near the existing track is kept, the isolated one is dropped
    assert len(out[1]) == 1
    np.testing.assert_allclose(out[1][0][:4], [2, 0, 42, 40])
    assert tracker.low_threshold == pytest.approx(0.25)


def test_low_confidence_detection_does_not_start_track():
    tracker = FaceTracker(threshold=0.5, max_gap=3)
    out = run(tracker, [[det(0, 0, score=0.3)], [det(0, 0, score=0.3)]])
    assert all(len(d) == 0 for d in out.values())


def test_max_gap_zero_matches_plain_detection():
    tracker = FaceTracker(threshold=0.2, max_gap=0)
    out = run(tracker, [[det(0, 0)], [], [det(0, 0)]])
    assert [len(out[i]) for i in range(3)] == [1, 0, 1]


def test_old_tracks_are_cleaned_up():
    tracker = FaceTracker(threshold=0.2, max_gap=2)
    tracker.update(np.array([det(0, 0)]))
    for _ in range(10):
        tracker.update(np.zeros((0, 5)))
    assert tracker.tracks == []


def test_held_box_overlapping_a_detection_is_dropped():
    tracker = FaceTracker(threshold=0.2, max_gap=3, iou_threshold=0.9, max_center_distance=0.1)
    # The face moves just too far for the gate, so a second track starts on it. The held
    # box of the first track overlaps the new detection and must not be drawn twice.
    out = run(tracker, [[det(0, 0)], [det(8, 0)]])
    assert tracker._next_id == 2  # two tracks were started
    assert len(out[1]) == 1
    np.testing.assert_allclose(out[1][0][:4], [8, 0, 48, 40])
