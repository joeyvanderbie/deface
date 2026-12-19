"""Support for 360 degree videos and photos in equirectangular projection.

Equirectangular frames map the full sphere of viewing directions to an image
with an aspect ratio of 2:1: the horizontal axis is the longitude (yaw, -180
to 180 degrees, wrapping around at the left and right edge), the vertical
axis the latitude (pitch, 90 degrees at the top to -90 at the bottom).

This causes three problems for face detection and tracking that this module
addresses:

- **Distortion.** Away from the horizon, faces are stretched horizontally,
  which the face detector was not trained for. :class:`EquirectDetector`
  therefore detects faces in overlapping undistorted perspective views of the
  sphere and maps the boxes back to the equirectangular frame.
- **The seam.** A face at the left/right edge is split in two parts and its
  coordinates jump when it crosses the edge. Boxes are therefore allowed to
  extend beyond the frame (x1 < 0 or x2 > width), with their center inside
  the frame, and overlap, interpolation and drawing take the wrap-around into
  account.
- **Camera motion.** When the camera turns, the content of the frame does not
  move by a 2D shift or affine transform. :class:`SphericalGMC` estimates the
  camera rotation between frames as a 3D rotation instead, and
  :class:`EquirectGeometry` moves boxes with it on the sphere.

Conventions: a viewing direction is a unit vector (x right, y up, z forward);
longitude 0 (the image center) is the z axis.
"""

import copy
from typing import List, Tuple

import cv2
import numpy as np


def is_equirect_shape(shape) -> bool:
    """Heuristic: equirectangular frames have an aspect ratio of 2:1 (within 1%,
    e.g. for sizes rounded to a multiple of 16)."""
    h, w = shape[:2]
    return h > 0 and abs(w / h - 2) <= 0.02


# Black bars: rows / columns at the frame edges whose pixels are all at most this bright
BAR_MAX_VALUE = 24


def find_equirect_area(frame: np.ndarray):
    """Find a 360 degree picture inside black bars (letterbox or pillarbox).

    Some 360 degree videos are exported as e.g. 1920x1080 with a 1920x960
    equirectangular picture between black bars. Returns the picture's area
    ``(y0, y1, x0, x1)`` if the frame has black bars and the picture inside them
    has the 2:1 shape of an equirectangular picture (while the whole frame does
    not), otherwise None.
    """
    if frame is None or frame.ndim < 2 or is_equirect_shape(frame.shape):
        return None
    gray = frame.max(axis=2) if frame.ndim == 3 else frame
    dark_rows = gray.max(axis=1) <= BAR_MAX_VALUE
    dark_cols = gray.max(axis=0) <= BAR_MAX_VALUE
    if dark_rows.all():
        return None  # completely dark frame
    y0 = int(np.argmax(~dark_rows))
    y1 = len(dark_rows) - int(np.argmax(~dark_rows[::-1]))
    x0 = int(np.argmax(~dark_cols))
    x1 = len(dark_cols) - int(np.argmax(~dark_cols[::-1]))
    if (y0, y1, x0, x1) == (0, frame.shape[0], 0, frame.shape[1]):
        return None
    if not is_equirect_shape((y1 - y0, x1 - x0)):
        return None
    return y0, y1, x0, x1


def pix_to_dir(x, y, width: int, height: int) -> np.ndarray:
    """Equirectangular pixel coordinates (any shape) to unit direction vectors (shape + (3,))."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    lon = x / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - y / height * np.pi
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)


def dir_to_lonlat(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = np.asarray(d, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    return lon, lat


def dir_to_pix(d: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unit direction vectors to equirectangular pixel coordinates (x in [0, width))."""
    lon, lat = dir_to_lonlat(d)
    return (lon + np.pi) / (2 * np.pi) * width, (np.pi / 2 - lat) / np.pi * height


def rotation_yaw_pitch_roll(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Rotation matrix (angles in radians) that turns the forward axis to the given yaw and pitch."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])  # positive pitch looks up
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return ry @ rx @ rz


def _border_points(box: np.ndarray, n: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = box[:4]
    t = np.linspace(0, 1, n)
    xs = np.concatenate([x1 + t * (x2 - x1), np.full(n, x2), x2 - t * (x2 - x1), np.full(n, x1)])
    ys = np.concatenate([np.full(n, y1), y1 + t * (y2 - y1), np.full(n, y2), y2 - t * (y2 - y1)])
    return xs, ys


def dirs_to_box(dirs: np.ndarray, center_dir: np.ndarray, width: int, height: int,
                contains_north: bool = False, contains_south: bool = False) -> np.ndarray:
    """Bounding box (x1, y1, x2, y2) in equirectangular pixels of a region given by its border directions.

    The x coordinates are unwrapped around the region's center, so the box may
    extend beyond the frame; its center is moved into [0, width).
    """
    lon, lat = dir_to_lonlat(dirs)
    clon, _ = dir_to_lonlat(center_dir)
    dlon = (lon - clon + np.pi) % (2 * np.pi) - np.pi
    px_per_rad = width / (2 * np.pi)
    ys = (np.pi / 2 - lat) / np.pi * height
    if contains_north or contains_south:
        # A region around a pole covers all longitudes
        x1, x2 = -width / 2, width / 2
        y1 = 0.0 if contains_north else ys.min()
        y2 = float(height) if contains_south else ys.max()
    else:
        x1, x2 = dlon.min() * px_per_rad, dlon.max() * px_per_rad
        y1, y2 = ys.min(), ys.max()
    cx = (clon + np.pi) * px_per_rad
    return normalize_box(np.array([cx + x1, y1, cx + x2, y2]), width)


def normalize_box(box: np.ndarray, width: int) -> np.ndarray:
    """Shift a box horizontally by a multiple of the width so that its center is in [0, width)."""
    box = np.array(box, dtype=np.float64)
    cx = (box[0] + box[2]) / 2
    shift = np.floor(cx / width) * width
    new_cx = cx - shift
    # Correct floating point rounding for centers right at the edge
    if new_cx < 0:
        shift -= width
    elif new_cx >= width:
        shift += width
    box[0] -= shift
    box[2] -= shift
    return box


def nearest_copy(box: np.ndarray, ref: np.ndarray, width: int) -> np.ndarray:
    """The copy of ``box`` (shifted by a multiple of the width) whose center is closest to ``ref``'s."""
    box = np.array(box, dtype=np.float64)
    d = (box[0] + box[2]) / 2 - (ref[0] + ref[2]) / 2
    k = np.round(d / width)
    box[0] -= k * width
    box[2] -= k * width
    return box


def box_to_center_dir(box: np.ndarray, width: int, height: int) -> np.ndarray:
    return pix_to_dir((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, width, height)


class EquirectGeometry:
    """Box operations on equirectangular frames: camera motion is a 3x3 rotation matrix
    (mapping viewing directions of the previous frame to the current one), and the
    horizontal axis wraps around."""

    wraps = True

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height

    def move(self, box: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Move a box with a camera rotation, by rotating its border on the sphere."""
        if np.allclose(rot, np.eye(3)):
            return np.array(box[:4], dtype=np.float64)
        w, h = self.width, self.height
        xs, ys = _border_points(box)
        dirs = pix_to_dir(xs, ys, w, h) @ rot.T
        center = box_to_center_dir(box, w, h) @ rot.T
        # Does the moved box contain a pole? (its border winds around it)
        lon, lat = dir_to_lonlat(dirs)
        winding = np.sum((np.diff(np.concatenate([lon, lon[:1]])) + np.pi) % (2 * np.pi) - np.pi)
        around_pole = abs(winding) > np.pi
        north = around_pole and center[1] > 0
        south = around_pole and center[1] <= 0
        return dirs_to_box(dirs, center, w, h, north, south)

    def iou(self, a: np.ndarray, b: np.ndarray) -> float:
        from deface.tracking import box_iou
        return box_iou(a[:4], nearest_copy(b[:4], a[:4], self.width))

    def lerp(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        b = nearest_copy(b[:4], a[:4], self.width)
        return normalize_box(np.asarray(a[:4], dtype=np.float64) + t * (b - np.asarray(a[:4])), self.width)

    def normalize(self, box: np.ndarray) -> np.ndarray:
        return normalize_box(box, self.width)

    def align(self, box: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """The copy of ``box`` (shifted by the frame width) closest to ``ref``."""
        return nearest_copy(np.asarray(box[:4], dtype=np.float64), ref[:4], self.width)


class PerspectiveView:
    """An undistorted perspective (gnomonic) view of the sphere."""

    def __init__(self, yaw: float, pitch: float, fov: float, size: int, width: int, height: int):
        self.rot = rotation_yaw_pitch_roll(yaw, pitch)
        self.size = size
        self.focal = size / 2 / np.tan(fov / 2)
        self.width, self.height = width, height
        u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
        rays = np.stack([(u - size / 2) / self.focal, -(v - size / 2) / self.focal, np.ones_like(u)], axis=-1)
        dirs = rays @ self.rot.T
        mx, my = dir_to_pix(dirs, width, height)
        self.map_x = (mx - 0.5).astype(np.float32)
        self.map_y = (my - 0.5).astype(np.float32)
        self.pole_px = {}
        for name, pole in (('north', np.array([0.0, 1, 0])), ('south', np.array([0.0, -1, 0]))):
            c = self.rot.T @ pole
            if c[2] > 1e-6:
                self.pole_px[name] = (self.focal * c[0] / c[2] + size / 2, -self.focal * c[1] / c[2] + size / 2)

    def render(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def tile_to_dirs(self, u, v) -> np.ndarray:
        u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        rays = np.stack([(u - self.size / 2) / self.focal, -(v - self.size / 2) / self.focal, np.ones_like(u)], axis=-1)
        return rays @ self.rot.T

    def box_to_equirect(self, box: np.ndarray) -> np.ndarray:
        xs, ys = _border_points(box)
        dirs = self.tile_to_dirs(xs, ys)
        center = self.tile_to_dirs((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

        def inside(p):
            return p is not None and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]

        return dirs_to_box(dirs, center, self.width, self.height,
                           inside(self.pole_px.get('north')), inside(self.pole_px.get('south')))


def default_views(width: int, height: int, size: int = None) -> List[PerspectiveView]:
    """Overlapping 90 degree perspective views that cover the whole sphere.

    8 views around the horizon (every 45 degrees), 4 views 55 degrees up and 4
    views 55 degrees down (every 90 degrees, offset by 45 degrees). Neighbouring
    views overlap by about half their size, so faces up to about 40 degrees wide
    are completely visible in at least one view. The view size defaults to the
    pixel density of the equirectangular frame at the horizon.
    """
    if size is None:
        size = int(np.ceil(width / np.pi / 32) * 32)
    fov = np.pi / 2
    views = [PerspectiveView(np.radians(y), 0.0, fov, size, width, height) for y in range(0, 360, 45)]
    for pitch in (55, -55):
        views += [PerspectiveView(np.radians(y), np.radians(pitch), fov, size, width, height)
                  for y in range(45, 360, 90)]
    return views


def wrap_nms(dets: np.ndarray, width: int, iou_threshold: float = 0.3) -> np.ndarray:
    """Non-maximum suppression with seam-aware overlap; keeps the highest scoring boxes."""
    from deface.tracking import box_iou
    order = np.argsort(-dets[:, 4])
    keep = []
    for i in order:
        if all(box_iou(dets[i, :4], nearest_copy(dets[j, :4], dets[i, :4], width)) <= iou_threshold for j in keep):
            keep.append(i)
    return dets[keep].reshape(-1, 5)


class EquirectDetector:
    """Detects faces in an equirectangular frame by running the face detector on
    undistorted perspective views and mapping the boxes back.

    Returned boxes are in equirectangular pixels; boxes on the seam extend beyond
    the frame (see the module documentation).
    """

    def __init__(self, centerface, width: int, height: int, views: List[PerspectiveView] = None):
        self.centerface = centerface
        self.width, self.height = width, height
        self.views = default_views(width, height) if views is None else views

    def __call__(self, frame: np.ndarray, threshold: float):
        in_shape = self.centerface.in_shape
        self.centerface.in_shape = None  # views are square: do not resize them to --scale
        try:
            all_dets = []
            for view in self.views:
                dets, _ = self.centerface(view.render(frame), threshold=threshold)
                for d in dets:
                    all_dets.append([*view.box_to_equirect(d[:4]), d[4]])
        finally:
            self.centerface.in_shape = in_shape
        if not all_dets:
            return np.empty((0, 5), dtype=np.float32), None
        dets = wrap_nms(np.array(all_dets, dtype=np.float64), self.width)
        return dets.astype(np.float32), None


def estimate_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimizing sum |R a_i - b_i|^2 (Kabsch algorithm) for unit vectors a, b of shape (N, 3)."""
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


class SphericalGMC:
    """Camera motion compensation for equirectangular frames.

    Like BoT-SORT's sparse optical flow mode, but the motion between two frames
    is estimated as a 3D camera rotation: tracked image points are converted to
    viewing directions and the rotation that maps them best is fitted with
    RANSAC (moving people and other outliers are ignored). Returns a 3x3
    rotation matrix that maps viewing directions of the previous frame to the
    current one.
    """

    def __init__(self, width: int, height: int, process_width: int = 1024,
                 ransac_iterations: int = 100, inlier_angle: float = np.radians(0.5), seed: int = 0):
        self.width, self.height = width, height
        self.scale = min(1.0, process_width / width)
        self.ransac_iterations = ransac_iterations
        self.inlier_cos = np.cos(inlier_angle)
        self.rng = np.random.default_rng(seed)
        self.feature_params = dict(maxCorners=1000, qualityLevel=0.01, minDistance=3, blockSize=3)
        self.prev_frame = None
        self.prev_points = None

    def _points_to_dirs(self, pts: np.ndarray) -> np.ndarray:
        return pix_to_dir(pts[:, 0] / self.scale, pts[:, 1] / self.scale, self.width, self.height)

    def apply(self, raw_frame: np.ndarray, detections=None) -> np.ndarray:
        frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2GRAY)
        if self.scale < 1.0:
            frame = cv2.resize(frame, (int(round(self.width * self.scale)), int(round(self.height * self.scale))),
                               interpolation=cv2.INTER_AREA)
        keypoints = cv2.goodFeaturesToTrack(frame, mask=None, **self.feature_params)
        rot = np.eye(3)
        if self.prev_frame is not None and self.prev_points is not None and len(self.prev_points) >= 3:
            matched, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_frame, frame, self.prev_points, None)
            ok = status.ravel().astype(bool)
            if ok.sum() >= 6:
                a = self._points_to_dirs(self.prev_points[ok].reshape(-1, 2))
                b = self._points_to_dirs(matched[ok].reshape(-1, 2))
                rot = self._ransac(a, b)
        self.prev_frame = frame
        self.prev_points = copy.copy(keypoints)
        return rot

    def _ransac(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        best_inliers = None
        n = len(a)
        for _ in range(self.ransac_iterations):
            idx = self.rng.choice(n, 3, replace=False)
            r = estimate_rotation(a[idx], b[idx])
            inliers = np.einsum('ij,ij->i', a @ r.T, b) > self.inlier_cos
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is None or best_inliers.sum() < 6:
            return np.eye(3)
        r = estimate_rotation(a[best_inliers], b[best_inliers])
        angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
        if angle > np.radians(30):  # implausible for consecutive frames
            return np.eye(3)
        return r

    def apply_to_stracks(self, stracks, rot: np.ndarray):
        """Move the Kalman filter states of BoT-SORT tracks with the camera rotation."""
        if np.allclose(rot, np.eye(3)):
            return
        geometry = EquirectGeometry(self.width, self.height)
        for st in stracks:
            box = st.tlbr
            moved = geometry.move(box, rot)
            cx, cy = (moved[0] + moved[2]) / 2, (moved[1] + moved[3]) / 2
            st.mean[:4] = [cx, cy, moved[2] - moved[0], moved[3] - moved[1]]


def draw_wrapped(frame: np.ndarray, box, draw_fn):
    """Apply ``draw_fn(frame, x1, y1, x2, y2)`` to a box that may cross the left/right edge
    of an equirectangular frame, by drawing on a horizontally wrapped copy."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    y1, y2 = max(0, y1), min(h - 1, y2)
    if x2 - x1 >= w:
        draw_fn(frame, 0, y1, w - 1, y2)
        return
    if x1 >= 0 and x2 <= w - 1:
        draw_fn(frame, x1, y1, x2, y2)
        return
    # Region [x1, x2] in wrapped coordinates: build it from both edges, draw, copy back
    xs = np.arange(x1, x2 + 1) % w
    patch = np.ascontiguousarray(frame[:, xs])
    draw_fn(patch, 0, y1, x2 - x1, y2)
    frame[:, xs] = patch
