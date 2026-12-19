import cv2
import numpy as np
import pytest

from deface.equirect import (
    EquirectGeometry, PerspectiveView, SphericalGMC, default_views, dir_to_pix, draw_wrapped,
    estimate_rotation, is_equirect_shape, pix_to_dir, rotation_yaw_pitch_roll, wrap_nms,
)
from deface.tracking_botsort import BotSortFaceTracker

W, H = 720, 360


def test_is_equirect_shape():
    assert is_equirect_shape((360, 720, 3))
    assert not is_equirect_shape((1080, 1920, 3))


def test_pixel_direction_roundtrip():
    xs, ys = np.array([0.5, 100.0, 360.0, 719.0]), np.array([10.0, 180.0, 90.0, 300.0])
    x2, y2 = dir_to_pix(pix_to_dir(xs, ys, W, H), W, H)
    np.testing.assert_allclose(x2, xs, atol=1e-6)
    np.testing.assert_allclose(y2, ys, atol=1e-6)
    # Image center looks forward (z), top is up (y)
    np.testing.assert_allclose(pix_to_dir(360, 180, W, H), [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(pix_to_dir(360, 0, W, H), [0, 1, 0], atol=1e-9)


def test_views_cover_the_whole_sphere():
    views = default_views(W, H)
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(20000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    covered = np.zeros(len(dirs), bool)
    for v in views:
        c = dirs @ v.rot  # camera coordinates of the view
        with np.errstate(divide='ignore', invalid='ignore'):
            u = v.focal * c[:, 0] / c[:, 2] + v.size / 2
            w = -v.focal * c[:, 1] / c[:, 2] + v.size / 2
        # Inside the view, with a margin of 10% of its size
        m = 0.1 * v.size
        covered |= (c[:, 2] > 0) & (u > m) & (u < v.size - m) & (w > m) & (w < v.size - m)
    assert covered.all()


def test_view_box_maps_back_to_equirect():
    view = PerspectiveView(np.radians(90), 0.0, np.pi / 2, 256, W, H)
    # Box around the view center (yaw 90 deg = x 540, horizon = y 180)
    box = view.box_to_equirect(np.array([118, 118, 138, 138]))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert cx == pytest.approx(540, abs=1)
    assert cy == pytest.approx(180, abs=1)
    # 20 px in a 256 px view with 90 deg FOV is ~8.9 deg ~ 17.9 equirect px
    assert box[2] - box[0] == pytest.approx(17.9, abs=0.5)


def test_view_box_on_the_seam_extends_beyond_the_frame():
    view = PerspectiveView(np.pi, 0.0, np.pi / 2, 256, W, H)  # looks at the seam
    box = view.box_to_equirect(np.array([118, 118, 138, 138]))
    assert box[0] < 0 < box[2] or box[0] < W < box[2]
    assert -1e-6 <= (box[0] + box[2]) / 2 <= W + 1e-6


def test_box_near_pole_is_wider():
    flat = PerspectiveView(0.0, 0.0, np.pi / 2, 256, W, H).box_to_equirect(np.array([118, 118, 138, 138]))
    high = PerspectiveView(0.0, np.radians(60), np.pi / 2, 256, W, H).box_to_equirect(np.array([118, 118, 138, 138]))
    # At 60 deg latitude, the same face is about 1 / cos(60 deg) = 2x wider in the frame
    # (a bit more, because the top of the box is even closer to the pole)
    assert 2.0 < (high[2] - high[0]) / (flat[2] - flat[0]) < 2.5


def test_yaw_rotation_moves_box_horizontally_with_wrap():
    geom = EquirectGeometry(W, H)
    rot = rotation_yaw_pitch_roll(np.radians(30), 0).T  # camera turns right: content moves left
    moved = geom.move(np.array([10.0, 170, 30, 190]), rot)
    # 30 deg = 60 px to the left: wraps around to the right edge
    np.testing.assert_allclose(moved, [W - 50, 170, W - 30, 190], atol=0.5)


def test_seam_aware_iou_and_lerp():
    geom = EquirectGeometry(W, H)
    a, b = np.array([W - 15.0, 100, W + 5, 120]), np.array([-5.0, 100, 15, 120])
    assert geom.iou(a, b) == pytest.approx(1 / 3)
    mid = geom.lerp(np.array([W - 20.0, 100, W, 120]), np.array([10.0, 100, 30, 120]), 0.5)
    # Halfway across the seam: center at x = 725 = 5 (normalized into the frame)
    np.testing.assert_allclose(mid, [-5, 100, 15, 120])


def test_wrap_nms_merges_duplicates_across_the_seam():
    dets = np.array([[W - 10.0, 100, W + 10, 120, 0.9], [-10.0, 100, 10, 120, 0.8], [300, 100, 320, 120, 0.7]])
    assert len(wrap_nms(dets, W)) == 2


def test_draw_wrapped_covers_both_edges():
    frame = np.zeros((H, W), np.uint8)
    draw_wrapped(frame, (W - 10, 50, W + 9, 60), lambda im, a, b, c, d: cv2.rectangle(im, (a, b), (c, d), 255, -1))
    assert frame[55, W - 10:].min() == 255 and frame[55, :10].min() == 255
    assert frame[55, 10:W - 10].max() == 0


def test_estimate_rotation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    r = rotation_yaw_pitch_roll(0.3, -0.2, 0.1)
    np.testing.assert_allclose(estimate_rotation(a, a @ r.T), r, atol=1e-9)


def _texture(w, h, seed=0):
    rng = np.random.default_rng(seed)
    small = (rng.random((h // 8, w // 8)) * 255).astype(np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.repeat(img[:, :, None], 3, axis=2)


def _rotate_equirect(img, rot):
    """Render an equirectangular image after the camera rotates by ``rot`` (directions d -> rot d)."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    d = pix_to_dir(xs + 0.5, ys + 0.5, w, h) @ rot  # source direction: rot.T d
    mx, my = dir_to_pix(d, w, h)
    return cv2.remap(img, (mx - 0.5).astype(np.float32), (my - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def test_spherical_gmc_estimates_camera_rotation():
    img = _texture(W, H)
    rot = rotation_yaw_pitch_roll(np.radians(4), np.radians(-2), np.radians(1.5))
    gmc = SphericalGMC(W, H)
    gmc.apply(img)
    est = gmc.apply(_rotate_equirect(img, rot))
    err = np.degrees(np.arccos(np.clip((np.trace(est.T @ rot) - 1) / 2, -1, 1)))
    assert err < 0.2


def test_tracker_follows_face_across_the_seam():
    frame = np.zeros((H, W, 3), np.uint8)
    tracker = BotSortFaceTracker(threshold=0.5, max_gap=5, cmc_method='none', projection='equirect', frame_size=(W, H), color_threshold=0)
    out = {}
    xs = [W - 40, W - 30, W - 20, None, W, W + 10, W + 20]  # crosses the right edge, missed once
    for x in xs:
        dets = np.zeros((0, 5)) if x is None else np.array([[x, 170, x + 20, 190, 0.9]])
        dets[:, [0, 2]] %= W if x is not None and x >= W else W + 1  # detector reports x1 inside the frame
        out.update(dict(tracker.update(dets, frame)))
    out.update(dict(tracker.flush()))
    assert tracker.bot.frame_id == len(xs)
    assert len(tracker.bot.tracked_stracks) == 1 and tracker.bot.tracked_stracks[0].track_id == 1
    # The missed frame is interpolated across the seam (center x = W - 0, i.e. on the edge)
    assert len(out[3]) == 1
    cx = (out[3][0][0] + out[3][0][2]) / 2
    assert min(cx, W - cx) == pytest.approx(0, abs=1)
    # Smoothing averages boxes across the seam correctly (not over the whole frame width)
    for f in range(len(xs)):
        assert len(out[f]) == 1 and out[f][0][2] - out[f][0][0] < 40


def test_anonymize_frame_handles_boxes_outside_and_across_the_edge():
    from deface.deface import anonymize_frame
    frame = (np.random.default_rng(0).random((H, W, 3)) * 255).astype(np.uint8)
    dets = np.array([[W + 50, 10, W + 90, 50, 0.9], [-80, 10, -40, 50, 0.9]], dtype=np.float32)
    # Flat frames: boxes outside the frame are skipped
    out = frame.copy()
    anonymize_frame(dets, out, 1.0, 'blur', True, False, None, 20)
    assert (out == frame).all()
    # 360 degree frames: a box across the right edge is drawn on both sides
    out = frame.copy()
    anonymize_frame(np.array([[W - 20, 100, W + 20, 140, 0.9]], dtype=np.float32), out, 1.0, 'solid', False, False,
                    None, 20, wrap=True)
    assert (out[120, W - 10:] == 0).all() and (out[120, :10] == 0).all()


def test_find_equirect_area_in_letterboxed_frame():
    from deface.equirect import find_equirect_area
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[60:1020] = (np.random.default_rng(0).random((960, 1920, 3)) * 255).astype(np.uint8)
    frame[:60] = 8  # compression noise in the black bars
    assert find_equirect_area(frame) == (60, 1020, 0, 1920)
    # A letterboxed picture that is not 2:1 is not treated as 360 degree video
    frame2 = np.zeros((1080, 1920, 3), np.uint8)
    frame2[140:940] = 128
    assert find_equirect_area(frame2) is None
    # Frames without bars, and 2:1 frames, are left as they are
    assert find_equirect_area(np.full((1080, 1920, 3), 128, np.uint8)) is None
    assert find_equirect_area(np.full((960, 1920, 3), 128, np.uint8)) is None
    # Pillarbox
    frame3 = np.zeros((1080, 2400, 3), np.uint8)
    frame3[:, 120:2280] = 200
    assert find_equirect_area(frame3) == (0, 1080, 120, 2280)


def test_letterboxed_360_video_is_processed_as_360(tmp_path):
    import imageio.v2 as iio
    from deface.centerface import CenterFace
    from deface.deface import video_detect
    pic = (np.random.default_rng(1).random((256, 512, 3)) * 255).astype(np.uint8)
    path = str(tmp_path / 'in.mp4')
    w = iio.get_writer(path, fps=10, codec='libx264', macro_block_size=1)
    for i in range(3):
        f = np.zeros((288, 512, 3), np.uint8)
        f[16:272] = np.roll(pic, 20 * i, axis=1)
        w.append_data(f)
    w.close()
    seen = []

    class Detector:
        in_shape = None

        def __call__(self, img, threshold):
            seen.append(img.shape)
            return np.zeros((0, 5), np.float32), None

    video_detect(path, str(tmp_path / 'out.mp4'), Detector(), 0.2, False, False, False, 'blur', 1.3, True, False,
                 {'codec': 'libx264'}, disable_progress_output=True, tracking=False)
    # The 360 degree detector runs on perspective views of the 512x256 picture (not on the bars)
    assert seen and all(s[0] == s[1] for s in seen)
    out = iio.get_reader(str(tmp_path / 'out.mp4')).get_data(0)
    assert out.shape[:2] == (288, 512) and out[:12].max() < 30  # bars kept
