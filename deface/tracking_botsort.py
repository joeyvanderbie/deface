"""Face tracking over video frames based on BoT-SORT.

This module combines the BoT-SORT multi-object tracker (``deface.botsort``,
ported from the reference implementation) with the deface specific parts of
the face tracking:

- **BoT-SORT** links detections over frames: a Kalman filter predicts where
  each face moves, camera motion compensation corrects these predictions for
  camera pans and shakes, and detections are assigned to tracks with optimal
  (Hungarian) matching in two steps: confident detections first, then weak
  detections for the remaining tracks. Faces that are lost are kept and found
  again with the same id (for at least ``max_gap`` frames). New tracks that
  BoT-SORT dropped after a single frame are re-linked (see ``RELINK_IOU``).
- **Look-ahead buffer.** Frames are released with a delay of ``max_gap``
  frames, so that gaps can be filled once a face is found again.
- **Gap filling with camera motion.** If a face is missed for up to
  ``max_gap`` frames and found again, its boxes before and after the gap are
  both moved to the missing frame using the estimated camera motion, and
  blended linearly.
- **Following lost faces.** If a face is not found again, its mask follows
  the Kalman prediction of BoT-SORT (which includes camera motion) for up to
  ``hold_frames`` frames (``--tracking-hold``).
- **Colour check.** If a face is not detected, the colours at its previous
  position (moved with the camera motion, or at the Kalman prediction) are
  compared with the previous frame; if they are nearly the same, the face is
  still considered there (for up to ``color_hold_seconds``).
- **Bodies (optional).** With ``use_bodies``, persons are tracked as well, faces
  are linked to the body whose head area they are in, and a face that is not
  detected moves along with its body (see ``BODY_MIN_VOTES``, ``follow_body``).
- **Backward tracking.** When a new face is found, weak detections in the
  buffered earlier frames are linked to it backward (following the camera
  motion), and its first box is held backward, so that faces entering the
  picture are masked from the first frames on. Faces found within the first
  ``2 * hold_frames`` frames of the video are held back to its first frame.
- **Smoothing.** Detected boxes are averaged over a few frames before and
  after (moved with the camera motion), so that masks change shape gradually.
- **Safety margin.** Estimated boxes (interpolated, predicted or held) are
  enlarged with the distance to the nearest detection of the face.
- **False positive filter.** Faces detected in fewer than ``min_detections``
  frames are not masked at all.
- **Reliability check.** Weak detections and estimated boxes are only used for
  faces that are confidently detected in a good part of the frames (see
  ``MIN_HITS`` and ``MIN_HIT_RATIO``), so flickering false positives are not
  extended.
- **Detections above the threshold** are used for all other faces.
- **360 degree video.** With ``projection='equirect'``, camera motion is
  estimated as a 3D rotation and all box operations take the wrap-around at
  the left and right edge into account (see ``deface.equirect``).
"""

import math
from collections import Counter, deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from deface.appearance import color_difference, crop_patch
from scipy.optimize import linear_sum_assignment

from deface.botsort import BoTSORT
from deface.equirect import EquirectGeometry, SphericalGMC
from deface.tracking import DUPLICATE_IOU, MIN_HITS, box_iou, expand_box

# A face is trusted (its weak detections used and its gaps filled) if it was
# confidently detected in at least MIN_HITS frames and in at least this fraction
# of the frames its track spans. BoT-SORT's motion model and camera motion
# compensation keep tracks on their faces much better than the simple tracker,
# so a lower ratio than the simple tracker's (0.5) can be used: on test videos,
# false positive tracks were confidently detected in less than 20% of their
# frames, while small or hard faces that are detected in only 25-50% of the
# frames would otherwise stay unmasked in many frames.
MIN_HIT_RATIO = 0.25

# Minimum IoU for linking a weak detection backward to a new track (the IoU
# threshold BoT-SORT uses for weak detections in its second association step)
BACKWARD_IOU = 0.5

# Re-linking: BoT-SORT drops a new track that is not detected again in the
# next frame, so faces that are only detected every few frames would never form
# tracks (and their gaps would not be filled). A new BoT-SORT track therefore
# continues an earlier face whose track BoT-SORT dropped up to max_gap frames
# before, if its first box overlaps the face's last box (moved with the camera)
# by at least RELINK_IOU and the box centers are closer than RELINK_DISTANCE
# face sizes. (Faces whose BoT-SORT track is still kept as lost are left to
# BoT-SORT, whose motion model finds them again more reliably.)
RELINK_IOU = 0.3
RELINK_DISTANCE = 0.5

# Smoothing keeps at least this part of the detected box covered on each side
# (the smoothed box is grown where needed), so that smoothing does not uncover
# a face.
SMOOTH_MAX_UNCOVERED = 0.05


# Bodies: a face is linked to the body whose head area it is in. The head area is
# described relative to the body box, in units of the body width: the face center
# may be at most BODY_MAX_DX body widths left or right of the body center, its
# center between BODY_DY_RANGE body widths below the top of the body box, and its
# width between BODY_SIZE_RANGE body widths. (For a standing person seen from the
# front, the face is about 0.35 body widths wide, with its center about 0.25 body
# widths below the top of the box.)
BODY_MAX_DX = 0.35
BODY_DY_RANGE = (-0.1, 0.6)
BODY_SIZE_RANGE = (0.1, 0.8)
# A face is linked to a body if it was found in that body's head area in at least
# BODY_MIN_VOTES frames, and in at least half of the frames where it was found in
# the head area of any body.
BODY_MIN_VOTES = 3
# Number of recent (face box, body box) pairs that are kept per face. In a frame
# without face detection, the face box of each of the BODY_REFERENCES nearest pairs
# is moved along with its body (shifted with the top center of the body box, and
# scaled with the body size, by at most BODY_MAX_SCALE), and the median is used.
# Body boxes change width and height a lot (arms, legs, occlusion, people close
# together), so the face size is not derived from the body size directly.
BODY_OFFSETS_KEPT = 30
BODY_REFERENCES = 3
BODY_MAX_SCALE = 1.25
# Body detections down to this score continue body tracks (BoT-SORT's default)
BODY_LOW_THRESHOLD = 0.1
# Body tracks: a new body track continues a body that was lost up to max_gap
# frames before, if its box overlaps the lost body's last box (moved with the
# camera) by at least BODY_RELINK_IOU (body tracks break more easily than faces
# are re-found, e.g. in blurred frames). While a body is lost, its predicted box is
# used for up to BODY_PREDICT_FRAMES frames.
BODY_RELINK_IOU = 0.3
BODY_PREDICT_FRAMES = 5
# In gaps between two detections, faces are placed on their body (instead of
# interpolated) when they are more than this many frames away from a detection
BODY_AFTER_FRAMES = 3
# Safety margin of face boxes placed on a body (frames of expand_box margin: 50%).
# Body boxes jitter by a good part of a small face per frame.
BODY_MARGIN_FRAMES = 5


def head_offset(face: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Position of a face box relative to a body box, in units of the body width:
    (center dx from the body center, top dy from the body top, width, height)."""
    bw = max(body[2] - body[0], 1e-6)
    dx = ((face[0] + face[2]) - (body[0] + body[2])) / 2 / bw
    return np.array([dx, (face[1] - body[1]) / bw, (face[2] - face[0]) / bw, (face[3] - face[1]) / bw])


def follow_body(face: np.ndarray, body_ref: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Move a face box seen with body box ``body_ref`` along to body box ``body``."""
    shift = np.array([(body[0] + body[2] - body_ref[0] - body_ref[2]) / 2, body[1] - body_ref[1]])
    area_ref = max((body_ref[2] - body_ref[0]) * (body_ref[3] - body_ref[1]), 1e-6)
    scale = math.sqrt(max((body[2] - body[0]) * (body[3] - body[1]), 1e-6) / area_ref)
    scale = min(max(scale, 1 / BODY_MAX_SCALE), BODY_MAX_SCALE)
    c = (face[:2] + face[2:4]) / 2 + shift
    half = (face[2:4] - face[:2]) / 2 * scale
    return np.concatenate([c - half, c + half])


def head_match_cost(face: np.ndarray, body: np.ndarray) -> Optional[float]:
    """How well a face fits the head area of a body (lower is better), None if it does not."""
    dx, dy, w, h = head_offset(face, body)
    cy = dy + h / 2
    if abs(dx) > BODY_MAX_DX or not BODY_DY_RANGE[0] <= cy <= BODY_DY_RANGE[1]:
        return None
    if not BODY_SIZE_RANGE[0] <= w <= BODY_SIZE_RANGE[1]:
        return None
    return abs(dx) + abs(cy - 0.25) + 0.5 * abs(math.log(w / 0.35))


class _SharedWarp:
    """Camera motion 'estimator' for the body tracker: returns the motion the face
    tracker estimated for the same frame, so it is computed only once."""

    def __init__(self):
        self.warp = np.eye(2, 3)

    def apply(self, img, dets=None):
        return self.warp


class _SharedRotation(_SharedWarp):
    """``_SharedWarp`` for 360 degree video (camera motion is a 3D rotation)."""

    def __init__(self, gmc: SphericalGMC):
        super().__init__()
        self.gmc = gmc
        self.warp = np.eye(3)

    def apply_to_stracks(self, stracks, rot):
        self.gmc.apply_to_stracks(stracks, rot)


def _to3x3(warp: np.ndarray) -> np.ndarray:
    warp = np.asarray(warp, dtype=np.float64)
    if warp.shape == (3, 3):
        return warp
    m = np.eye(3)
    m[:2] = warp
    return m


def warp_box(box: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Move an (x1, y1, x2, y2) box with a 3x3 similarity transform (center moved, size scaled)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = box[2] - box[0], box[3] - box[1]
    ncx, ncy, _ = m @ np.array([cx, cy, 1.0])
    s = np.sqrt(abs(np.linalg.det(m[:2, :2])))
    return np.array([ncx - s * w / 2, ncy - s * h / 2, ncx + s * w / 2, ncy + s * h / 2])


class FlatGeometry:
    """Box operations on normal (flat) frames: camera motion is a 2D similarity transform."""

    wraps = False

    def move(self, box, m):
        return warp_box(box, m)

    def iou(self, a, b):
        return box_iou(a[:4], b[:4])

    def lerp(self, a, b, t):
        a, b = np.asarray(a[:4], dtype=np.float64), np.asarray(b[:4], dtype=np.float64)
        return a + t * (b - a)

    def normalize(self, box):
        return np.asarray(box[:4], dtype=np.float64)

    def align(self, box, ref):
        return np.asarray(box[:4], dtype=np.float64)


class _FaceRecord:
    """Observations of one BoT-SORT track, by frame index."""

    def __init__(self, frame_idx: int, threshold: float, track_id: int):
        self.threshold = threshold
        self.track_id = track_id  # current BoT-SORT track of this face
        self.dets: Dict[int, Tuple[np.ndarray, float]] = {}  # matched detections
        self.preds: Dict[int, np.ndarray] = {}  # Kalman predictions while lost
        self.smooth_cache: Dict[int, np.ndarray] = {}  # smoothed boxes of final frames
        self.color: Dict[int, np.ndarray] = {}  # boxes where the lost face's colours were found
        self.patch: Optional[Tuple[int, np.ndarray]] = None  # (frame, image patch) of the latest box
        self.body_votes: Counter = Counter()  # body track id -> frames the face was in its head area
        self.body_offsets = deque(maxlen=BODY_OFFSETS_KEPT)  # (frame, body id, head_offset)
        self.last_anchor = -1  # last frame in which the face was placed on its body
        self.anchor_box: Optional[np.ndarray] = None  # box in that frame
        self.first_seen = frame_idx
        self.last_seen = frame_idx
        self.hits = 0
        self.detections = 0  # number of frames with a detection (not reduced by pruning)

    def add(self, frame_idx: int, box: np.ndarray, score: float):
        if frame_idx not in self.dets:
            self.detections += 1
        self.dets[frame_idx] = (np.asarray(box, dtype=float), float(score))
        self.first_seen = min(self.first_seen, frame_idx)
        self.last_seen = max(self.last_seen, frame_idx)
        if score > self.threshold:
            self.hits += 1

    @property
    def last_known(self) -> int:
        """Last frame with a detection, a colour match or a position on its body."""
        return max(self.last_seen, max(self.color, default=self.last_seen), self.last_anchor)

    def known_box(self, frame_idx: int) -> np.ndarray:
        """Detected, colour matched or body placed box in a frame that has one."""
        if frame_idx in self.dets:
            return self.dets[frame_idx][0]
        if frame_idx in self.color:
            return self.color[frame_idx]
        return self.anchor_box

    def link(self, frame_idx: int, body_id: int, face: np.ndarray, body: np.ndarray):
        self.body_votes[body_id] += 1
        self.body_offsets.append((frame_idx, body_id, face, body))

    @property
    def body(self) -> Optional[int]:
        """Track id of the body this face belongs to, if known (see ``BODY_MIN_VOTES``)."""
        if not self.body_votes:
            return None
        body_id, votes = self.body_votes.most_common(1)[0]
        if votes >= BODY_MIN_VOTES and 2 * votes >= sum(self.body_votes.values()):
            return body_id
        return None

    def references(self, frame_idx: int, body_id: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """The (face box, body box) pairs nearest in time to ``frame_idx``."""
        refs = sorted((abs(f - frame_idx), i) for i, (f, b, _, _) in enumerate(self.body_offsets) if b == body_id)
        return [self.body_offsets[i][2:] for _, i in refs[:BODY_REFERENCES]]

    def score_before(self, frame_idx: int) -> float:
        """Score of the last detection up to ``frame_idx``."""
        frames = [f for f in self.dets if f <= frame_idx]
        return self.dets[max(frames)][1] if frames else self.threshold

    @property
    def reliable(self) -> bool:
        span = self.last_seen - self.first_seen + 1
        # A face that belongs to a tracked body is trusted without the ratio check
        return self.hits >= MIN_HITS and (self.hits / span >= MIN_HIT_RATIO or self.body is not None)

    def prune(self, min_frame: int):
        for f in [f for f in self.dets if f < min_frame]:
            del self.dets[f]
        for f in [f for f in self.preds if f < min_frame]:
            del self.preds[f]
        for f in [f for f in self.smooth_cache if f < min_frame]:
            del self.smooth_cache[f]
        for f in [f for f in self.color if f < min_frame]:
            del self.color[f]


class BotSortFaceTracker:
    """Face tracker based on BoT-SORT, with the same interface as :class:`deface.tracking.FaceTracker`.

    Usage::

        tracker = BotSortFaceTracker(threshold=0.2, max_gap=60)
        for frame in frames:
            dets, _ = centerface(frame, threshold=tracker.low_threshold)
            for frame_idx, final_dets in tracker.update(dets, frame):
                ...  # anonymize the frame with index frame_idx
        for frame_idx, final_dets in tracker.flush():
            ...

    Args:
        threshold: Detection threshold (``--thresh``). Detections above it are
            always used and can start new tracks.
        max_gap: Maximum number of consecutive frames a face may be missed and
            still be interpolated, and the output delay (``--tracking-frames``).
        iou_threshold: Minimum IoU between a detection and a track's predicted
            box in BoT-SORT's first association step. Default: 0.2 (BoT-SORT's
            default ``match_thresh`` of 0.8).
        cmc_method: Camera motion compensation: 'sparseOptFlow', 'orb', 'sift',
            'ecc' or 'none'. For equirectangular frames, any method other than
            'none' uses the 3D rotation estimate of ``SphericalGMC``.
        frame_rate: Video frame rate.
        low_threshold_factor: Weak detections down to ``threshold * low_threshold_factor``
            are used to continue existing tracks.
        hold_seconds: How long (at most) a lost face is still masked, following
            its predicted motion (``--tracking-hold``). Also limits how long a
            face is masked before it is first detected.
        projection: 'flat' or 'equirect' (360 degree video).
        frame_size: (width, height) of the frames, required for 'equirect'.
        min_detections: Faces detected in fewer frames than this (counting the
            look-ahead buffer) are dropped as false positives
            (``--tracking-min-detections``). 1 keeps every confident detection.
        smooth_frames: Detected boxes are smoothed over this many frames before
            and after (``--tracking-smooth``), after moving them with the camera
            motion, so that the mask shape changes gradually. 0 disables it.
        color_threshold: Colour check (``--tracking-color``): when a face is not
            detected, the colours at its position in the previous frame are
            compared with the same position (moved with the camera motion, or
            the Kalman prediction) in the current frame. If the mean colour
            difference (0-1, see ``deface.appearance``) is at most this value,
            the face is considered still there. 0 disables the check.
        color_hold_seconds: The colour check keeps a face for at most this long
            after it was last detected (``--tracking-color-hold``).
        use_bodies: Also track bodies (persons), passed to ``update``: faces are
            linked to the body whose head area they are in, and placed on that
            body in frames where they are not detected (``--tracking-bodies``).
        body_hold_seconds: Faces are placed on their body for at most this long
            before or after they were detected (``--tracking-body-hold``).
        body_threshold: Body detections above this score start body tracks; weaker
            ones (down to 0.1) only continue them.
    """

    def __init__(
            self,
            threshold: float,
            max_gap: int = 60,
            iou_threshold: Optional[float] = None,
            cmc_method: str = 'sparseOptFlow',
            frame_rate: float = 30,
            low_threshold_factor: float = 0.5,
            hold_seconds: float = 0.5,
            projection: str = 'flat',
            frame_size: Optional[Tuple[int, int]] = None,
            min_detections: int = 3,
            smooth_frames: int = 3,
            color_threshold: float = 0.08,
            color_hold_seconds: float = 2.0,
            use_bodies: bool = False,
            body_hold_seconds: float = 5.0,
            body_threshold: float = 0.5,
    ):
        if max_gap < 0:
            raise ValueError('max_gap must be >= 0')
        self.color_threshold = max(0.0, color_threshold)
        self.color_hold_frames = max(0, int(round(color_hold_seconds * (frame_rate or 30))))
        self.min_detections = max(1, min_detections)
        self.smooth_frames = max(0, smooth_frames)
        if iou_threshold is None:
            iou_threshold = 0.2
        frame_rate = frame_rate or 30
        self.threshold = threshold
        self.low_threshold = threshold * low_threshold_factor
        self.max_gap = max_gap
        self.hold_frames = max(0, int(round(hold_seconds * frame_rate)))

        if projection == 'equirect':
            if frame_size is None:
                raise ValueError('frame_size is required for equirectangular frames')
            width, height = frame_size
            self.geometry = EquirectGeometry(width, height)
            gmc = SphericalGMC(width, height) if cmc_method != 'none' else None
            wrap_width = width
        elif projection == 'flat':
            self.geometry = FlatGeometry()
            gmc, wrap_width = None, None
        else:
            raise ValueError(f'Unknown projection {projection}')

        # Keep lost tracks for at least about a second (BoT-SORT's default), and long
        # enough to find faces again after gaps that can still be interpolated
        lost_frames = max(frame_rate, max_gap + 1, self.hold_frames)
        self.bot = BoTSORT(
            track_high_thresh=threshold,
            track_low_thresh=self.low_threshold - 1e-6,
            new_track_thresh=threshold,
            track_buffer=math.ceil(lost_frames * 30 / frame_rate),
            match_thresh=1.0 - iou_threshold,
            cmc_method='none' if (cmc_method == 'none' or gmc is not None) else cmc_method,
            frame_rate=frame_rate,
            fuse_score=False,
            gmc=gmc,
            wrap_width=wrap_width,
        )
        self.use_bodies = use_bodies
        self.body_hold_frames = max(0, int(round(body_hold_seconds * frame_rate)))
        self.body_low_threshold = BODY_LOW_THRESHOLD
        self._bodies: Dict[int, Dict[int, np.ndarray]] = {}  # frame -> body id -> box
        self._body_alias: Dict[int, int] = {}  # body track id -> body id (the first track of the body)
        self._body_last: Dict[int, Tuple[int, np.ndarray]] = {}  # body id -> (frame, box) last found
        if use_bodies:
            self._shared_warp = _SharedRotation(gmc) if gmc is not None else _SharedWarp()
            self.body_bot = BoTSORT(
                track_high_thresh=body_threshold,
                track_low_thresh=BODY_LOW_THRESHOLD,
                new_track_thresh=body_threshold + 0.1,
                track_buffer=math.ceil(lost_frames * 30 / frame_rate),
                match_thresh=0.8,
                frame_rate=frame_rate,
                fuse_score=False,
                gmc=self._shared_warp,
                wrap_width=wrap_width,
            )
        self.records: Dict[int, _FaceRecord] = {}  # BoT-SORT track id -> face
        self._frame_idx = -1
        self._pending = deque()
        self._orphans: Dict[int, np.ndarray] = {}  # frame -> confident detections no track used
        self._unused: Dict[int, np.ndarray] = {}  # frame -> weak detections no track used
        self._warps: Dict[int, np.ndarray] = {}  # frame f -> 3x3 camera motion from frame f-1 to f

    # Camera motion

    def _transform(self, src: int, dst: int) -> np.ndarray:
        """3x3 camera motion transform from frame ``src`` to frame ``dst``."""
        m = np.eye(3)
        for f in range(min(src, dst) + 1, max(src, dst) + 1):
            m = self._warps.get(f, np.eye(3)) @ m
        return m if dst >= src else np.linalg.inv(m)

    def _move(self, box: np.ndarray, src: int, dst: int) -> np.ndarray:
        return self.geometry.move(box, self._transform(src, dst))

    # Tracking

    def update(self, dets, frame, bodies=None) -> List[Tuple[int, np.ndarray]]:
        """Add detections and the image of the next frame.

        Args:
            dets: Array of shape (N, 5) with rows (x1, y1, x2, y2, score), as
                returned by CenterFace (run at ``self.low_threshold``).
            frame: The frame image (RGB), used for camera motion compensation.
            bodies: With ``use_bodies``: person detections (N, 5), down to
                ``self.body_low_threshold``.

        Returns:
            List of ``(frame_idx, dets)`` for frames that are now final, in order.
        """
        t = self._frame_idx = self._frame_idx + 1
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)

        self.bot.update(dets, frame)
        self._warps[t] = _to3x3(self.bot.last_warp) if t > 0 else np.eye(3)

        updated = [tr for tr in self.bot.tracked_stracks if tr.frame_id == self.bot.frame_id]
        bodies_t = self._update_bodies(t, bodies, frame) if self.use_bodies else {}
        links = self._assign_bodies([np.asarray(tr.det_tlbr, dtype=np.float64) for tr in updated], bodies_t)

        used_boxes = []
        new_records = []
        for track, link in zip(updated, links):
            rec = self.records.get(track.track_id)
            if rec is None:
                rec = self._relink_body(link[0], t) if link is not None else None
                if rec is None:
                    rec = self._relink(track, t)
                if rec is None:
                    rec = _FaceRecord(t, self.threshold, track.track_id)
                    new_records.append(rec)
                rec.track_id = track.track_id
                self.records[track.track_id] = rec
            rec.add(t, track.det_tlbr, track.score)
            if link is not None:
                rec.link(t, *link)
            used_boxes.append(track.det_tlbr)
        if bodies_t:
            # Faces that are not detected, but whose body is: remember where they are
            for rec in self.records.values():
                if t in rec.dets or t - rec.last_seen > self.body_hold_frames:
                    continue
                box = self._anchor_box(rec, t)
                if box is not None:
                    rec.last_anchor, rec.anchor_box = t, box
        for track in self.bot.lost_stracks:
            rec = self.records.get(track.track_id)
            if rec is not None:
                # Kalman prediction including camera motion
                rec.preds[t] = self.geometry.normalize(track.tlbr)

        self._check_colors(t, frame)

        unused = [d for d in dets if not any(np.allclose(d[:4], u) for u in used_boxes)]
        self._unused[t] = np.array([d for d in unused if d[4] <= self.threshold]).reshape(-1, 5)
        self._orphans[t] = np.array([d for d in unused if d[4] > self.threshold]).reshape(-1, 5)

        for rec in new_records:
            self._extend_backward(rec)

        self._pending.append(t)
        released = []
        while self._pending and self._pending[0] <= t - self.max_gap:
            f = self._pending.popleft()
            released.append((f, self._finalize(f)))
        self._cleanup()
        return released

    def _check_colors(self, t: int, frame: np.ndarray):
        """Colour check: keep faces that were not detected, but whose colours are still in place."""
        if self.color_threshold <= 0 or self.color_hold_frames <= 0 or frame is None:
            return
        wrap = self.geometry.wraps
        for rec in list(self.records.values()):
            if t in rec.dets:
                continue
            if rec.patch is None or rec.patch[0] != t - 1 or t - rec.last_seen > self.color_hold_frames:
                continue
            prev_box = rec.known_box(t - 1)
            # Where the face would be if it did not move (only the camera moved), and
            # where BoT-SORT predicts it (if the face moved on)
            candidates = [self.geometry.normalize(self._move(prev_box, t - 1, t))]
            if t in rec.preds:
                candidates.append(rec.preds[t])
            best, best_diff, best_patch = None, None, None
            for box in candidates:
                patch = crop_patch(frame, box, wrap=wrap)
                if patch is None:
                    continue
                diff = color_difference(rec.patch[1], patch)
                if best is None or diff < best_diff:
                    best, best_diff, best_patch = box, diff, patch
            if best is not None and best_diff <= self.color_threshold:
                rec.color[t] = np.asarray(best, dtype=np.float64)
                rec.patch = (t, best_patch)
        # Remember the colours of every detected face for the next frame
        for rec in self.records.values():
            if t in rec.dets:
                patch = crop_patch(frame, rec.dets[t][0], wrap=wrap)
                rec.patch = None if patch is None else (t, patch)

    # Bodies

    def _update_bodies(self, t: int, bodies, frame) -> Dict[int, np.ndarray]:
        """Track the bodies of this frame; returns body track id -> box of the bodies found."""
        bodies = np.zeros((0, 5)) if bodies is None else np.asarray(bodies, dtype=np.float64).reshape(-1, 5)
        self._shared_warp.warp = self.bot.last_warp
        self.body_bot.update(bodies, frame)
        found = {}
        new = []
        for tr in self.body_bot.tracked_stracks:
            if tr.frame_id != self.body_bot.frame_id:
                continue
            box = self.geometry.normalize(tr.det_tlbr)
            if tr.track_id in self._body_alias:
                found[self._body_alias[tr.track_id]] = box
            else:
                new.append((tr.track_id, box))
        for track_id, box in new:
            # A new body track: does it continue a lost body?
            best, best_iou = track_id, BODY_RELINK_IOU
            for body_id, (last_f, last_box) in self._body_last.items():
                if body_id in found or t - last_f - 1 > self.max_gap:
                    continue
                iou = self.geometry.iou(self._move(last_box, last_f, t), box)
                if iou >= best_iou:
                    best, best_iou = body_id, iou
            self._body_alias[track_id] = best
            found[best] = box
        for body_id, box in found.items():
            self._body_last[body_id] = (t, box)
        result = dict(found)
        for tr in self.body_bot.lost_stracks:
            body_id = self._body_alias.get(tr.track_id)
            if body_id is not None and body_id not in result and t - self._body_last[body_id][0] <= BODY_PREDICT_FRAMES:
                result[body_id] = self.geometry.normalize(tr.tlbr)  # Kalman prediction
        self._bodies[t] = result
        return found

    def _assign_bodies(self, faces: List[np.ndarray], bodies: Dict[int, np.ndarray]):
        """For each face box: (body id, head_offset) of the body whose head area it is in, or None.

        Faces and bodies are matched one to one, with optimal (Hungarian) matching."""
        links = [None] * len(faces)
        if not faces or not bodies:
            return links
        ids = list(bodies)
        big = 1e6
        cost = np.full((len(faces), len(ids)), big)
        for i, face in enumerate(faces):
            for j, bid in enumerate(ids):
                c = head_match_cost(self.geometry.align(face, bodies[bid]), bodies[bid])
                if c is not None:
                    cost[i, j] = c
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < big:
                body = bodies[ids[j]]
                links[i] = (ids[j], faces[i], body)
        return links

    def _relink_body(self, body_id: int, t: int) -> Optional[_FaceRecord]:
        """An earlier face that belongs to the body in whose head area a new face track starts."""
        alive = {tr.track_id for tr in self.bot.tracked_stracks if tr.frame_id == self.bot.frame_id}
        best = None
        for rec in self.records.values():
            if rec.body != body_id or rec.track_id in alive or rec.last_seen >= t:
                continue
            if t - rec.last_known - 1 > max(self.max_gap, self.body_hold_frames):
                continue
            if best is None or rec.last_seen > best.last_seen:
                best = rec
        if best is None:
            return None
        # The face continues with the new track: stop BoT-SORT from also continuing the old one
        for old in [tr for tr in self.bot.lost_stracks if tr.track_id == best.track_id]:
            old.mark_removed()
            self.bot.lost_stracks.remove(old)
            self.bot.removed_stracks.append(old)
        self.records.pop(best.track_id, None)
        best.track_id = None  # set by the caller's track
        return best

    def _anchor_box(self, rec: _FaceRecord, f: int) -> Optional[np.ndarray]:
        """Box of a face placed on its body in frame ``f`` (if its body was found there)."""
        body_id = rec.body
        if body_id is None:
            return None
        body = self._bodies.get(f, {}).get(body_id)
        if body is None:
            return None
        if f > rec.last_seen and f - rec.last_seen > self.body_hold_frames:
            return None
        if f < rec.first_seen and rec.first_seen - f > self.body_hold_frames:
            return None
        refs = rec.references(f, body_id)
        if not refs:
            return None
        boxes = [follow_body(self.geometry.align(face, ref), ref, self.geometry.align(body, ref)) for face, ref in refs]
        boxes = [self.geometry.align(b, boxes[0]) for b in boxes]
        return self.geometry.normalize(np.median(boxes, axis=0))

    def _relink(self, track, t: int) -> Optional[_FaceRecord]:
        """Find the earlier face a new BoT-SORT track continues, if any (see ``RELINK_IOU``)."""
        box = np.asarray(track.det_tlbr, dtype=np.float64)
        alive = {tr.track_id for tr in self.bot.tracked_stracks + self.bot.lost_stracks}
        best, best_dist = None, None
        for rec in list(self.records.values()):
            last = rec.last_known
            gap = t - last - 1
            if last >= t or gap > self.max_gap or rec.track_id in alive:
                continue
            expected = self.geometry.align(self._move(rec.known_box(last), last, t), box)
            iou = box_iou(expected, box)
            size = max(expected[2] - expected[0], expected[3] - expected[1], box[2] - box[0], box[3] - box[1])
            ce = (expected[:2] + expected[2:]) / 2
            cb = (box[:2] + box[2:]) / 2
            dist = np.linalg.norm(ce - cb) / max(size, 1e-6)
            if iou < RELINK_IOU or dist > RELINK_DISTANCE:
                continue
            if best is None or dist < best_dist:
                best, best_dist = rec, dist
        if best is None:
            return None
        self.records.pop(best.track_id, None)
        best.track_id = track.track_id
        return best

    def _extend_backward(self, rec: _FaceRecord):
        """Backward tracking: link unused weak detections in buffered frames to a new face."""
        if not self._pending:
            return
        for f in range(rec.first_seen - 1, self._pending[0] - 1, -1):
            if rec.first_seen - f - 1 > self.max_gap:
                break
            unused = self._unused.get(f)
            if unused is None or len(unused) == 0:
                continue
            expected = self._move(rec.dets[rec.first_seen][0], rec.first_seen, f)
            ious = [self.geometry.iou(expected, d[:4]) for d in unused]
            best = int(np.argmax(ious))
            if ious[best] >= BACKWARD_IOU:
                rec.add(f, unused[best, :4], unused[best, 4])
                self._unused[f] = np.delete(unused, best, axis=0)

    def _smoothed(self, rec: _FaceRecord, f: int) -> np.ndarray:
        """The detected box of a face in frame ``f``, smoothed over neighbouring frames.

        Gaussian weighted average of the face's detected boxes within
        ``smooth_frames`` frames before and after, each moved to frame ``f`` with
        the camera motion. The result still covers the detected box up to
        ``SMOOTH_MAX_UNCOVERED`` of its size on each side.
        """
        raw = np.asarray(rec.dets[f][0][:4], dtype=np.float64)
        k = self.smooth_frames
        if k == 0:
            return raw
        sigma = max(k / 2, 0.5)
        total, weights = raw.copy(), 1.0
        for d in range(1, k + 1):
            # Use frames before and after in pairs, so that steady motion or size
            # changes do not shift the average (e.g. at the start or end of a track)
            if f - d not in rec.dets or f + d not in rec.dets:
                continue
            w = math.exp(-0.5 * (d / sigma) ** 2)
            for g in (f - d, f + d):
                total += w * self.geometry.align(self._move(rec.dets[g][0], g, f), raw)
            weights += 2 * w
        smooth = total / weights
        margin = SMOOTH_MAX_UNCOVERED * np.array([raw[2] - raw[0], raw[3] - raw[1]] * 2)
        inner = raw + margin * np.array([1, 1, -1, -1])
        return np.concatenate([np.minimum(smooth[:2], inner[:2]), np.maximum(smooth[2:], inner[2:])])

    def _det_box(self, rec: _FaceRecord, f: int) -> np.ndarray:
        box = rec.smooth_cache.get(f)
        if box is None:
            box = self._smoothed(rec, f)
            if f + self.smooth_frames <= self._frame_idx:
                rec.smooth_cache[f] = box  # all frames it depends on are known
        return box

    def _box_at(self, rec: _FaceRecord, f: int) -> Optional[Tuple[np.ndarray, float, bool]]:
        """Box of a face in frame ``f``, if any: (box, score, detected in this frame)."""
        if rec.detections < self.min_detections:
            return None  # detected in too few frames: probably a false positive
        if f in rec.dets:
            score = rec.dets[f][1]
            if score > self.threshold or rec.reliable:
                return self._det_box(rec, f), score, True
            return None
        if not rec.reliable:
            return None
        if f in rec.color:
            # Not detected, but its colours are still in place
            return rec.color[f], rec.score_before(f), False
        hold = min(rec.hits, self.hold_frames)
        interpolated = self._interpolate(rec, f)
        anchor = self._anchor_box(rec, f)
        if interpolated is not None and (anchor is None or interpolated[3] <= BODY_AFTER_FRAMES):
            return interpolated[:3]
        if anchor is not None:
            # Not detected, but its body is: the face moves along with its body. (In
            # long gaps this is more accurate than interpolation, as errors of the
            # camera motion estimate add up over the frames.)
            return expand_box(anchor, BODY_MARGIN_FRAMES), rec.score_before(f), False
        if f < rec.first_seen:
            # Hold the first box backward, following the camera motion. Faces found
            # within the first 2 * hold_frames frames of the video are masked from
            # its first frame on (they were most likely there, but not detected).
            if rec.first_seen - f <= hold or rec.first_seen <= 2 * self.hold_frames:
                box, score = self._det_box(rec, rec.first_seen), rec.dets[rec.first_seen][1]
                return expand_box(self._move(box, rec.first_seen, f), rec.first_seen - f), score, False
            return None
        prev = self._previous(rec, f)
        if prev is None:
            return None
        prev_f, pbox, pscore = prev
        if f - prev_f <= hold:
            # Face lost: follow the Kalman prediction (or the last box, moved with the camera)
            box = rec.preds.get(f) if prev_f in rec.dets else None
            if box is None:
                box = self._move(pbox, prev_f, f)
            return expand_box(box, f - prev_f), pscore, False
        return None

    def _previous(self, rec: _FaceRecord, f: int):
        """(frame, box, score) of the last detection or colour match of a face before ``f``."""
        before = [g for g in rec.dets if g < f] + [g for g in rec.color if g < f]
        if not before:
            return None
        prev_f = max(before)
        if prev_f in rec.dets:
            return prev_f, self._det_box(rec, prev_f), rec.dets[prev_f][1]
        return prev_f, rec.color[prev_f], rec.score_before(prev_f)

    def _interpolate(self, rec: _FaceRecord, f: int):
        """Box of a face in a gap between two detections (or a colour match and a detection):
        (box, score, False, frames to the nearest of both)."""
        prev = self._previous(rec, f)
        after = [g for g in rec.dets if g > f]
        if prev is None or not after:
            return None
        prev_f, pbox, pscore = prev
        next_f = min(after)
        if next_f - prev_f - 1 > self.max_gap:
            return None
        # Interpolate between both, after moving them to frame f
        nbox, nscore = self._det_box(rec, next_f), rec.dets[next_f][1]
        a, b = self._move(pbox, prev_f, f), self._move(nbox, next_f, f)
        box = self.geometry.lerp(a, b, (f - prev_f) / (next_f - prev_f))
        distance = min(f - prev_f, next_f - f)
        return expand_box(box, distance), min(pscore, nscore), False, distance

    def _finalize(self, f: int) -> np.ndarray:
        orphans = self._orphans.pop(f, np.zeros((0, 5)))
        out = [list(d) for d in orphans] if self.min_detections <= 1 else []
        candidates = []
        for rec in list(self.records.values()):
            res = self._box_at(rec, f)
            if res is not None:
                box = [*self.geometry.normalize(res[0]), res[1]]
                if res[2] and res[1] > self.threshold:
                    out.append(box)  # confident detection
                else:
                    candidates.append(box)
        for cand in sorted(candidates, key=lambda d: d[4], reverse=True):
            if all(self.geometry.iou(np.asarray(cand[:4]), np.asarray(k[:4])) <= DUPLICATE_IOU for k in out):
                out.append(cand)
        return np.array(out, dtype=np.float32).reshape(-1, 5)

    def _cleanup(self):
        oldest_needed = self._pending[0] if self._pending else self._frame_idx + 1
        min_frame = oldest_needed - max(self.max_gap + 1, self.hold_frames, self.smooth_frames)
        for tid in [tid for tid, rec in self.records.items() if rec.last_known < min_frame]:
            del self.records[tid]
        for rec in list(self.records.values()):
            rec.prune(min_frame)
        for d in (self._unused, self._warps, self._orphans, self._bodies):
            for f in [f for f in d if f < min_frame]:
                del d[f]
        for body_id in [b for b, (f, _) in self._body_last.items() if f < min_frame]:
            del self._body_last[body_id]
        for track_id in [tid for tid, b in self._body_alias.items() if b not in self._body_last]:
            del self._body_alias[track_id]

    def flush(self) -> List[Tuple[int, np.ndarray]]:
        """Release all remaining frames (call after the last frame)."""
        released = []
        while self._pending:
            f = self._pending.popleft()
            released.append((f, self._finalize(f)))
        self.records = {}
        self._unused = {}
        self._warps = {}
        self._orphans = {}
        self._bodies = {}
        self._body_alias = {}
        self._body_last = {}
        return released
