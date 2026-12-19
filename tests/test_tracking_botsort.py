import numpy as np
import pytest

from deface.botsort import BoTSORT
from deface.botsort.gmc import GMC
from deface.botsort.matching import bbox_ious, linear_assignment
from deface.tracking import expand_box
from deface.tracking_botsort import BotSortFaceTracker, warp_box


def det(x, y, size=40, score=0.9):
    return [x, y, x + size, y + size, score]


def textured_frames(shifts, size=(240, 320), seed=0):
    """Frames of a random texture, moved by the given cumulative (dx, dy) camera shifts."""
    rng = np.random.default_rng(seed)
    big = (rng.random((size[0] + 200, size[1] + 200)) * 255).astype(np.uint8)
    big = np.repeat(big[:, :, None], 3, axis=2)
    frames = []
    for dx, dy in shifts:
        # Camera moves by (-dx, -dy), so image content moves by (dx, dy)
        frames.append(np.ascontiguousarray(big[100 - dy:100 - dy + size[0], 100 - dx:100 - dx + size[1]]))
    return frames


def run(tracker, dets_per_frame, frames=None):
    out = {}
    if frames is None:
        frames = [np.zeros((240, 320, 3), np.uint8)] * len(dets_per_frame)
    for dets, frame in zip(dets_per_frame, frames):
        out.update(dict(tracker.update(np.array(dets, dtype=np.float32).reshape(-1, 5), frame)))
    out.update(dict(tracker.flush()))
    assert sorted(out) == list(range(len(dets_per_frame)))
    return out


# Ported BoT-SORT components

def test_linear_assignment_is_optimal_and_respects_threshold():
    matches, ua, ub = linear_assignment(np.array([[0.5, 0.6], [0.55, 0.9]]), thresh=0.8)
    assert sorted(map(tuple, matches)) == [(0, 1), (1, 0)]
    matches, ua, ub = linear_assignment(np.array([[0.1, 0.9], [0.2, 0.95]]), thresh=0.8)
    assert list(map(tuple, matches)) == [(0, 0)]
    assert list(ua) == [1] and list(ub) == [1]
    matches, ua, ub = linear_assignment(np.zeros((0, 3)), thresh=0.8)
    assert len(matches) == 0 and list(ub) == [0, 1, 2]


def test_bbox_ious():
    ious = bbox_ious([[0, 0, 9, 9]], [[5, 0, 14, 9], [20, 20, 30, 30]])
    np.testing.assert_allclose(ious, [[1 / 3, 0]])


def test_gmc_estimates_camera_motion():
    frames = textured_frames([(0, 0), (6, -4)])
    gmc = GMC(method='sparseOptFlow')
    gmc.apply(frames[0])
    warp = gmc.apply(frames[1])
    np.testing.assert_allclose(warp[:, 2], [6, -4], atol=1.0)
    np.testing.assert_allclose(warp[:, :2], np.eye(2), atol=0.02)


def test_gmc_rejects_implausible_estimates():
    np.testing.assert_allclose(GMC._sanitize(np.array([[0.0, 0, 248], [0, 0, 408]]), (480, 640, 3)), np.eye(2, 3))
    np.testing.assert_allclose(GMC._sanitize(np.array([[1.0, 0, 400], [0, 1, 0]]), (480, 640, 3)), np.eye(2, 3))
    h = np.array([[1.01, 0, 12], [0, 1.01, -3]])
    np.testing.assert_allclose(GMC._sanitize(h, (480, 640, 3)), h)


def test_botsort_keeps_id_of_moving_object():
    bs = BoTSORT(track_high_thresh=0.5, new_track_thresh=0.5, cmc_method='none', fuse_score=False)
    frame = np.zeros((240, 320, 3), np.uint8)
    ids = []
    for i in range(10):
        if i == 5:
            out = bs.update(np.zeros((0, 5)), frame)  # missed frame
            continue
        out = bs.update(np.array([det(10 + 6 * i, 50)], dtype=float), frame)
        ids.append([t.track_id for t in out if t.is_activated])
    assert all(i == [1] for i in ids[1:])


def test_warp_box():
    m = np.array([[2.0, 0, 10], [0, 2.0, 5], [0, 0, 1]])
    np.testing.assert_allclose(warp_box(np.array([0, 0, 10, 10]), m), [10, 5, 30, 25])


# deface face tracker on top of BoT-SORT

def test_confident_detections_are_used_with_min_detections_1():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none', min_detections=1)
    out = run(tracker, [[det(0, 0)], [det(200, 100, score=0.6)], []])
    assert len(out[0]) == 1 and len(out[1]) == 1


def test_faces_detected_in_one_frame_are_dropped():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none')
    out = run(tracker, [[det(0, 0)], [det(200, 100, score=0.6)], []])
    assert len(out[0]) == 0 and len(out[1]) == 0


def test_faces_detected_in_two_frames_are_dropped_by_default():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none')
    out = run(tracker, [[det(0, 0)], [det(0, 0)], [], []])
    assert [len(out[i]) for i in range(4)] == [0, 0, 0, 0]


def test_faces_detected_in_three_frames_are_kept():
    # Also if detections are weak, or come later (look-ahead)
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none')
    out = run(tracker, [[det(0, 0)], [det(0, 0, score=0.3)], [det(0, 0)], [det(200, 100)], [],
                        [det(200, 100)], [det(200, 100)]])
    assert len(out[0]) == 1
    assert any(np.allclose(d[:4], [200, 100, 240, 140]) for d in out[3])
    # With min_detections=2, two detections are enough
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none', min_detections=2)
    out = run(tracker, [[det(0, 0)], [det(0, 0, score=0.3)], [], []])
    assert len(out[0]) == 1


def test_face_detected_every_third_frame_is_tracked():
    # BoT-SORT drops a new track that is not detected in the next frame; such faces
    # are re-linked, so the gaps are filled
    # (max_gap=6: frame 0 is released when the look-ahead buffer holds 3 detections)
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=6, cmc_method='none')
    out = run(tracker, [[det(2 * t, 0)] if t % 3 == 0 else [] for t in range(13)])
    assert [len(out[t]) for t in range(13)] == [1] * 13
    assert len(set(map(id, tracker.records.values()))) <= 1


def test_face_found_at_video_start_is_masked_from_frame_0():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=30, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.5)
    # hold_frames = 5: faces first found within frame 10 are masked from frame 0 on
    out = run(tracker, [[] for _ in range(9)] + [[det(0, 0)] for _ in range(10)])
    assert all(len(out[t]) == 1 for t in range(19))
    # A face found later is only held backward for hold_frames frames
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=30, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.5)
    out = run(tracker, [[] for _ in range(15)] + [[det(0, 0)] for _ in range(10)])
    assert [len(out[t]) for t in range(25)] == [0] * 10 + [1] * 15


def test_smoothing_reduces_box_jitter_but_keeps_face_covered():
    rng = np.random.default_rng(1)
    raw = []
    for t in range(30):
        s = 40 + rng.uniform(-4, 4)
        x, y = 100 + 2 * t + rng.uniform(-2, 2), 50 + rng.uniform(-2, 2)
        raw.append([x, y, x + s, y + s, 0.9])
    sizes = {}
    for k in (0, 3):
        tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', smooth_frames=k)
        out = run(tracker, [[d] for d in raw])
        boxes = np.array([out[t][0][:4] for t in range(30)])
        sizes[k] = boxes[:, 2] - boxes[:, 0]
        for b, r in zip(boxes, raw):
            w = r[2] - r[0]
            assert b[0] <= r[0] + 0.05 * w + 1e-3 and b[2] >= r[2] - 0.05 * w - 1e-3
    np.testing.assert_allclose(sizes[0], [r[2] - r[0] for r in raw], atol=1e-3)
    assert np.abs(np.diff(sizes[3])).mean() < 0.6 * np.abs(np.diff(sizes[0])).mean()


def test_gap_is_interpolated():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none', color_threshold=0)
    out = run(tracker, [[det(0, 0)], [det(6, 0)], [], [det(18, 0)], [det(24, 0)]])
    assert len(out[2]) == 1
    np.testing.assert_allclose(out[2][0][:4], expand_box([12, 0, 52, 40], 1), atol=1e-3)


def test_gap_is_interpolated_with_camera_motion():
    # Static face, but the camera shakes: the face moves with the image content
    shifts = [(0, 0), (8, 0), (-6, 4), (10, -6), (2, 2)]
    frames = textured_frames(shifts)
    dets = [[det(100 + dx, 80 + dy)] for dx, dy in shifts]
    dets[2] = []  # detector misses the face in frame 2
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, color_threshold=0)
    out = run(tracker, dets, frames)
    assert len(out[2]) == 1
    # Without camera motion compensation the box would be interpolated to x ~ 109
    np.testing.assert_allclose(out[2][0][:4], expand_box([94, 84, 134, 124], 1), atol=1.5)


def test_lost_face_is_held_for_a_few_frames():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=10, cmc_method='none', color_threshold=0)
    out = run(tracker, [[det(0, 0)], [det(0, 0)], [det(0, 0)]] + [[]] * 6)
    # Detected in 3 frames, so held for 3 frames
    assert [len(out[i]) for i in range(9)] == [1] * 6 + [0] * 3


def test_single_detection_is_not_extended():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none', min_detections=1)
    out = run(tracker, [[], [det(0, 0)], [], []])
    assert [len(out[i]) for i in range(4)] == [0, 1, 0, 0]


def test_flickering_false_positive_is_not_extended():
    # Reliability is judged when a frame leaves the look-ahead buffer; with a buffer
    # longer than this clip, all frames are judged with the complete track
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=20, cmc_method='none')
    # Confidently detected in 2 of 10 frames (20%), otherwise only weakly
    frames = [[det(0, 0, score=0.6)], [det(0, 0, score=0.6)]] + [[det(0, 0, score=0.3)]] * 8
    out = run(tracker, frames)
    assert [len(out[i]) for i in range(10)] == [1, 1] + [0] * 8


def test_weak_detections_continue_reliable_track():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=0, cmc_method='none')
    out = run(tracker, [
        [det(0, 0)], [det(0, 0)], [det(0, 0)],
        [det(1, 0, score=0.3), det(200, 150, score=0.3)],
        [det(0, 0)],
    ])
    assert len(out[3]) == 1
    np.testing.assert_allclose(out[3][0][:4], [1, 0, 41, 40])
    assert tracker.low_threshold == pytest.approx(0.25)


def test_backward_tracking_links_weak_detections():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none')
    out = run(tracker, [
        [det(0, 0, score=0.3), det(200, 150, score=0.3)],
        [det(2, 0, score=0.3)],
        [det(4, 0)],
        [det(6, 0)],
        [det(8, 0)],
    ])
    assert len(out[0]) == 1
    np.testing.assert_allclose(out[0][0][:4], [0, 0, 40, 40])
    np.testing.assert_allclose(out[1][0][:4], [2, 0, 42, 40])


def test_backward_hold_at_video_start():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=10, cmc_method='none')
    out = run(tracker, [[], [], [], [det(0, 0)], [det(0, 0)], [det(0, 0)], [det(0, 0)]])
    assert all(len(out[i]) == 1 for i in range(7))


def test_two_crossing_faces_keep_their_tracks():
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none')
    frames = []
    for i in range(12):
        frames.append([det(20 + 10 * i, 50), det(140 - 10 * i, 50)])
    run(tracker, frames)
    assert tracker.bot.frame_id == 12
    # The face that started on the left (track 1) has moved to the right, and the
    # other way around: no identity switch when the boxes overlap at frame 6
    positions = {t.track_id: t.det_tlbr[0] for t in tracker.bot.tracked_stracks}
    assert positions == {1: pytest.approx(130), 2: pytest.approx(30)}


# Colour check

def face_frames(positions, size=(240, 320), face=40, seed=0):
    """Frames of a random background with a bright 'face' square at the given (x, y) (None: no face)."""
    rng = np.random.default_rng(seed)
    background = (rng.random((size[0], size[1], 3)) * 255).astype(np.uint8)
    frames = []
    for pos in positions:
        f = background.copy()
        if pos is not None:
            x, y = pos
            f[y:y + face, x:x + face] = (230, 180, 150)
            f[y + 10:y + 16, x + 8:x + 32] = (40, 30, 30)
        frames.append(f)
    return frames


def test_color_check_keeps_undetected_face_in_place():
    # Face detected in frames 0-4, then the detector loses it, but it is still there
    frames = face_frames([(100, 80)] * 30)
    dets = [[det(100, 80)] for _ in range(5)] + [[] for _ in range(25)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.1, color_hold_seconds=2)
    out = run(tracker, dets, frames)
    # Held by colour for 2 s (20 frames) after the last detection, then 1 frame (hold_seconds)
    assert [len(out[t]) for t in range(30)] == [1] * 26 + [0] * 4
    np.testing.assert_allclose(out[10][0][:4], [100, 80, 140, 120], atol=1e-3)


def test_color_check_stops_when_face_leaves():
    # The face is gone from frame 8 on: the background is visible there
    frames = face_frames([(100, 80)] * 8 + [None] * 12)
    dets = [[det(100, 80)] for _ in range(5)] + [[] for _ in range(15)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.1)
    out = run(tracker, dets, frames)
    assert [len(out[t]) for t in range(20)] == [1] * 9 + [0] * 11  # frames 5-7 by colour, 8 held


def test_color_check_follows_camera_motion():
    shifts = [(3 * t, 0) for t in range(12)]
    frames = textured_frames(shifts)
    dets = [[det(100 + dx, 80 + dy)] for dx, dy in shifts[:4]] + [[] for _ in range(8)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, frame_rate=10, hold_seconds=0)
    out = run(tracker, dets, frames)
    assert all(len(out[t]) == 1 for t in range(12))
    np.testing.assert_allclose(out[11][0][:4], [133, 80, 173, 120], atol=1.5)


def test_color_check_can_be_disabled():
    frames = face_frames([(100, 80)] * 12)
    dets = [[det(100, 80)] for _ in range(5)] + [[] for _ in range(7)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=3, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.1, color_threshold=0)
    out = run(tracker, dets, frames)
    assert [len(out[t]) for t in range(12)] == [1] * 6 + [0] * 6


def test_crop_patch_wraps_around_for_360_frames():
    from deface.appearance import crop_patch
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[:, :10] = 255
    frame[:, 190:] = 255
    p = crop_patch(frame, [190, 10, 210, 30], wrap=True)
    assert p is not None and p.min() > 250
    assert crop_patch(frame, [190, 10, 210, 30], wrap=False) is None  # half outside the frame


# Bodies

from deface.tracking_botsort import follow_body, head_match_cost


def body(x, y, w=60, h=170, score=0.9):
    return [x, y, x + w, y + h, score]


def test_head_match_cost_accepts_faces_in_the_head_area_only():
    b = np.array(body(100, 50)[:4], dtype=float)
    assert head_match_cost(np.array([118, 55, 140, 77.0]), b) is not None  # head of the body
    assert head_match_cost(np.array([118, 150, 140, 172.0]), b) is None  # at belly height
    assert head_match_cost(np.array([150, 55, 172, 77.0]), b) is None  # beside the head
    assert head_match_cost(np.array([128, 55, 132, 59.0]), b) is None  # far too small


def test_follow_body_moves_face_with_the_body_top():
    face = np.array([118, 55, 140, 77.0])
    moved = follow_body(face, np.array([100, 50, 160, 220.0]), np.array([130, 60, 190, 230.0]))
    np.testing.assert_allclose(moved, face + [30, 10, 30, 10])


def run_bodies(tracker, faces, bodies, frames=None):
    out = {}
    if frames is None:
        frames = [np.zeros((240, 320, 3), np.uint8)] * len(faces)
    for f, b, frame in zip(faces, bodies, frames):
        out.update(dict(tracker.update(np.array(f, dtype=np.float32).reshape(-1, 5), frame,
                                       np.array(b, dtype=np.float32).reshape(-1, 5))))
    out.update(dict(tracker.flush()))
    return out


def test_face_follows_its_body_while_not_detected():
    # A person walks to the right; the face is not detected from frame 10 on (turned away)
    n = 30
    faces = [[det(18 + 4 * t, 55, size=22)] if t < 10 else [] for t in range(n)]
    bodies = [[body(4 * t, 50)] for t in range(n)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.2, color_threshold=0, use_bodies=True, body_hold_seconds=1.5)
    out = run_bodies(tracker, faces, bodies)
    # Placed on the body for 1.5 s (15 frames) after the last detection
    assert [len(out[t]) for t in range(n)] == [1] * 25 + [0] * 5
    for t in (12, 20, 24):
        face = np.array([18 + 4 * t, 55, 40 + 4 * t, 77])
        box = out[t][0][:4]
        assert box[0] <= face[0] and box[1] <= face[1] and box[2] >= face[2] and box[3] >= face[3]
        assert box[2] - box[0] < 2 * 22  # not much larger than the face
    # Without bodies, the face is only held for hold_seconds
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.2, color_threshold=0)
    out = run(tracker, faces)
    assert [len(out[t]) for t in range(n)] == [1] * 12 + [0] * 18


def test_face_is_not_linked_to_another_body():
    # The face is beside the body, not on its head: no body placing
    n = 20
    faces = [[det(100, 55, size=22)] if t < 8 else [] for t in range(n)]
    bodies = [[body(10, 50)] for t in range(n)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.2, color_threshold=0, use_bodies=True)
    out = run_bodies(tracker, faces, bodies)
    assert [len(out[t]) for t in range(n)] == [1] * 10 + [0] * 10


def test_broken_body_track_is_relinked():
    # The body detector misses the body for 8 frames, then BoT-SORT starts a new
    # track for it: the face stays linked to it
    n = 30
    faces = [[det(18 + 2 * t, 55, size=22)] if t < 8 else [] for t in range(n)]
    bodies = [[body(2 * t, 50)] if not 10 <= t < 18 else [] for t in range(n)]
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=10, cmc_method='none', frame_rate=10,
                                 hold_seconds=0.2, color_threshold=0, use_bodies=True, body_hold_seconds=2)
    out = run_bodies(tracker, faces, bodies)
    assert all(len(out[t]) == 1 for t in range(18, 28))


def test_body_detector_finds_persons():
    import os
    from deface.bodies import MODELS, cache_dir
    if not os.path.isfile(os.path.join(cache_dir(), MODELS['nano'][0])):
        pytest.skip('body detection model not downloaded')
    import imageio.v2 as iio
    from deface.bodies import BodyDetector
    img = iio.imread(os.path.join(os.path.dirname(__file__), '..', 'examples', 'city.jpg'))
    persons = BodyDetector('nano')(img, 0.3)
    assert len(persons) >= 10
    assert (persons[:, 2] > persons[:, 0]).all() and (persons[:, 3] > persons[:, 1]).all()
