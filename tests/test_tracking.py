import numpy as np
import pytest

from deface.tracking import FaceTracker, expand_box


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
    tracker = FaceTracker(threshold=0.2, max_gap=3, min_detections=2)
    out = run(tracker, [[det(0, 0)], [], [det(20, 10)]])
    assert len(out[1]) == 1
    # Interpolated, with the safety margin for 1 frame of distance to a detection
    np.testing.assert_allclose(out[1][0][:4], expand_box([10, 5, 50, 45], 1))


def test_gap_longer_than_max_gap_is_not_interpolated():
    tracker = FaceTracker(threshold=0.2, max_gap=1, min_detections=2)
    out = run(tracker, [[det(0, 0)], [det(0, 0)], [], [], [det(0, 0)], [det(0, 0)]])
    # Frame 2 is held (within max_gap after the last detection). Frame 3 is not covered:
    # the gap is too long to interpolate, and the new track is not yet confirmed when
    # frame 3 leaves the buffer, so it is not held backward.
    assert [len(out[i]) for i in range(6)] == [1, 1, 1, 0, 1, 1]
    assert tracker._next_id == 2


def test_last_box_is_held_when_face_disappears():
    tracker = FaceTracker(threshold=0.2, max_gap=2, min_detections=2)
    out = run(tracker, [[det(0, 0)], [det(0, 0)], [], [], [], []])
    assert [len(out[i]) for i in range(6)] == [1, 1, 1, 1, 0, 0]
    np.testing.assert_allclose(out[3][0][:4], expand_box([0, 0, 40, 40], 2))


def test_hold_is_limited_by_number_of_detections():
    tracker = FaceTracker(threshold=0.2, max_gap=10)
    out = run(tracker, [[det(0, 0)], [det(0, 0)], [det(0, 0)]] + [[]] * 6)
    # Seen in 3 frames, so held for 3 frames although max_gap is 10
    assert [len(out[i]) for i in range(9)] == [1] * 6 + [0] * 3


def test_single_detection_is_dropped():
    # A face detected in a single frame only is most likely a false positive
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    out = run(tracker, [[], [det(0, 0)], [], []])
    assert [len(out[i]) for i in range(4)] == [0, 0, 0, 0]


def test_single_detection_is_kept_with_min_detections_1():
    # ... unless min_detections=1: then it is masked in that frame only
    tracker = FaceTracker(threshold=0.2, max_gap=3, min_detections=1)
    out = run(tracker, [[], [det(0, 0)], [], []])
    assert [len(out[i]) for i in range(4)] == [0, 1, 0, 0]


def test_faces_need_three_detections_by_default():
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    out = run(tracker, [[det(0, 0)], [det(0, 0, score=0.15)], [], []])
    assert len(out[0]) == 0
    tracker = FaceTracker(threshold=0.2, max_gap=3)
    out = run(tracker, [[det(0, 0)], [det(0, 0, score=0.15)], [det(0, 0)], []])
    assert len(out[0]) == 1


def test_distant_detection_is_not_matched():
    tracker = FaceTracker(threshold=0.2, max_gap=3, min_detections=2)
    # Face jumps far away: this must be a different face, so frame 1 should not be
    # filled with a box between the two positions.
    out = run(tracker, [[det(0, 0)], [det(0, 0)], [], [det(500, 500)], [det(500, 500)]])
    assert len(out[2]) == 2  # held box of the first face, backward-held box of the second one
    np.testing.assert_allclose(sorted(out[2][:, 0].tolist()), [-2, 498])
    assert len(tracker.tracks) == 0


def test_two_faces_keep_separate_tracks():
    tracker = FaceTracker(threshold=0.2, max_gap=3, min_detections=2)
    out = run(tracker, [
        [det(0, 0), det(200, 0)],
        [det(200, 0)],
        [det(4, 0), det(200, 0)],
    ])
    boxes = sorted(out[1][:, 0].tolist())
    np.testing.assert_allclose(boxes, [0, 200])  # interpolated box at x 2..42 with safety margin


def test_low_confidence_detection_continues_track_only():
    tracker = FaceTracker(threshold=0.5, max_gap=0)
    out = run(tracker, [
        [det(0, 0, score=0.9)],
        [det(0, 0, score=0.9)],
        [det(2, 0, score=0.3), det(300, 300, score=0.3)],
    ])
    # The weak detection near the existing track is kept, the isolated one is dropped
    assert len(out[2]) == 1
    np.testing.assert_allclose(out[2][0][:4], [2, 0, 42, 40])
    assert tracker.low_threshold == pytest.approx(0.25)


def test_low_confidence_detection_does_not_start_track():
    tracker = FaceTracker(threshold=0.5, max_gap=3)
    out = run(tracker, [[det(0, 0, score=0.3)], [det(0, 0, score=0.3)]])
    assert all(len(d) == 0 for d in out.values())


def test_max_gap_zero_matches_plain_detection():
    tracker = FaceTracker(threshold=0.2, max_gap=0, min_detections=1)
    out = run(tracker, [[det(0, 0)], [], [det(0, 0)]])
    assert [len(out[i]) for i in range(3)] == [1, 0, 1]


def test_old_tracks_are_cleaned_up():
    tracker = FaceTracker(threshold=0.2, max_gap=2)
    tracker.update(np.array([det(0, 0)]))
    for _ in range(10):
        tracker.update(np.zeros((0, 5)))
    assert tracker.tracks == []


def test_held_box_overlapping_a_detection_is_dropped():
    tracker = FaceTracker(threshold=0.2, max_gap=3, iou_threshold=0.9, max_center_distance=0.1,
                          min_detections=1)
    # The face moves just too far for the gate, so a second track starts on it. The held
    # box of the first track overlaps the new detection and must not be drawn twice.
    out = run(tracker, [[det(0, 0)], [det(8, 0)]])
    assert tracker._next_id == 2  # two tracks were started
    assert len(out[1]) == 1
    np.testing.assert_allclose(out[1][0][:4], [8, 0, 48, 40])


def test_jittery_motion_keeps_one_track():
    # Small face moving 5 px per frame with +-3 px detection jitter, and a missed frame
    rng = np.random.default_rng(0)
    frames = []
    for i in range(20):
        jitter = rng.uniform(-3, 3, size=2)
        frames.append([] if i % 4 == 2 else [det(100 - 5 * i + jitter[0], 50 + jitter[1], size=18)])
    tracker = FaceTracker(threshold=0.2, max_gap=10)
    out = run(tracker, frames)
    assert tracker._next_id == 1
    assert all(len(out[i]) == 1 for i in range(20))


def test_backward_tracking_links_weak_detections():
    # The face is only weakly detected in the first frames (no track exists yet). Once a
    # confident detection starts a track, the weak detections are linked backward.
    tracker = FaceTracker(threshold=0.5, max_gap=5)
    out = run(tracker, [
        [det(0, 0, score=0.3), det(300, 300, score=0.3)],
        [det(3, 0, score=0.3)],
        [det(6, 0, score=0.9)],
        [det(9, 0, score=0.9)],
    ])
    assert len(out[0]) == 1
    np.testing.assert_allclose(out[0][0][:4], [0, 0, 40, 40])
    np.testing.assert_allclose(out[1][0][:4], [3, 0, 43, 40])


def test_backward_hold_at_video_start():
    tracker = FaceTracker(threshold=0.2, max_gap=10)
    out = run(tracker, [[], [], [], [det(0, 0)], [det(0, 0)], [det(0, 0)], [det(0, 0)]])
    # Seen in 4 frames: its first box is held backward over the 3 frames before
    assert all(len(out[i]) == 1 for i in range(7))


def test_flickering_false_positive_is_not_extended():
    # Confidently detected only once, then kept alive by weak detections only: this
    # looks like a false positive, so only its confident detection is used.
    tracker = FaceTracker(threshold=0.5, max_gap=5)
    frames = [[det(0, 0, score=0.6)], [det(0, 0, score=0.6)]] + [[det(0, 0, score=0.3)]] * 6
    out = run(tracker, frames)
    assert [len(out[i]) for i in range(8)] == [1, 1, 0, 0, 0, 0, 0, 0]


def test_safety_margin_grows_and_is_capped():
    np.testing.assert_allclose(expand_box([0, 0, 40, 20], 0), [0, 0, 40, 20])
    np.testing.assert_allclose(expand_box([0, 0, 40, 20], 2), [-4, -2, 44, 22])
    np.testing.assert_allclose(expand_box([0, 0, 40, 20], 100), [-10, -5, 50, 25])


def test_hold_is_limited_by_hold_frames():
    tracker = FaceTracker(threshold=0.2, max_gap=10, hold_frames=2)
    out = run(tracker, [[det(0, 0)]] * 5 + [[]] * 5)
    assert [len(out[i]) for i in range(10)] == [1] * 7 + [0] * 3
