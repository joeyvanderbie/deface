"""Face tracking over video frames based on BoT-SORT.

This module combines the BoT-SORT multi-object tracker (``deface.botsort``,
ported from the reference implementation) with the deface specific parts of
the face tracking:

- **BoT-SORT** links detections over frames: a Kalman filter predicts where
  each face moves, camera motion compensation (sparse optical flow on the whole
  frame) corrects these predictions for camera pans and shakes, and detections
  are assigned to tracks with optimal (Hungarian) matching in two steps:
  confident detections first, then weak detections for the remaining tracks.
  Faces that are lost are kept for a while and found again with the same id.
- **Look-ahead buffer.** Frames are released with a delay of ``max_gap``
  frames, so that gaps can be filled once a face is found again.
- **Gap filling with camera motion.** If a face is missed for up to
  ``max_gap`` frames and found again, its boxes before and after the gap are
  both moved to the missing frame using the estimated camera motion, and
  blended linearly. If it is not found again, the Kalman prediction of
  BoT-SORT (which includes camera motion) is used for a few frames.
- **Backward tracking.** When a new face is found, weak detections in the
  buffered earlier frames are linked to it backward (following the camera
  motion), and its first box is held backward, so that faces at the start of a
  video or entering the picture are masked from the first frames on.
- **Reliability check.** Weak detections and filled-in boxes are only used for
  faces that are confidently detected in most frames (see ``MIN_HITS`` and
  ``MIN_HIT_RATIO``), so flickering false positives are not extended.
- **Detections above the threshold are always used**, as without tracking.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from deface.botsort import BoTSORT
from deface.tracking import DUPLICATE_IOU, MIN_HIT_RATIO, MIN_HITS, box_iou

# Minimum IoU for linking a weak detection backward to a new track (the IoU
# threshold BoT-SORT uses for weak detections in its second association step)
BACKWARD_IOU = 0.5


def _to3x3(warp: np.ndarray) -> np.ndarray:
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


class _FaceRecord:
    """Observations of one BoT-SORT track, by frame index."""

    def __init__(self, frame_idx: int, threshold: float):
        self.threshold = threshold
        self.dets: Dict[int, Tuple[np.ndarray, float]] = {}  # matched detections
        self.preds: Dict[int, np.ndarray] = {}  # Kalman predictions while lost
        self.first_seen = frame_idx
        self.last_seen = frame_idx
        self.hits = 0

    def add(self, frame_idx: int, box: np.ndarray, score: float):
        self.dets[frame_idx] = (np.asarray(box, dtype=float), float(score))
        self.first_seen = min(self.first_seen, frame_idx)
        self.last_seen = max(self.last_seen, frame_idx)
        if score > self.threshold:
            self.hits += 1

    @property
    def reliable(self) -> bool:
        span = self.last_seen - self.first_seen + 1
        return self.hits >= MIN_HITS and self.hits / span >= MIN_HIT_RATIO

    def hold_frames(self, max_gap: int) -> int:
        return min(max_gap, self.hits)

    def prune(self, min_frame: int):
        for f in [f for f in self.dets if f < min_frame]:
            del self.dets[f]
        for f in [f for f in self.preds if f < min_frame]:
            del self.preds[f]


class BotSortFaceTracker:
    """Face tracker based on BoT-SORT, with the same interface as :class:`deface.tracking.FaceTracker`.

    Usage::

        tracker = BotSortFaceTracker(threshold=0.2, max_gap=3)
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
            still be filled in, and the output delay (``--tracking-frames``).
        iou_threshold: Minimum IoU between a detection and a track's predicted
            box in BoT-SORT's first association step. Default: 0.2 (BoT-SORT's
            default ``match_thresh`` of 0.8).
        cmc_method: Camera motion compensation: 'sparseOptFlow', 'orb', 'sift',
            'ecc' or 'none'.
        frame_rate: Video frame rate. BoT-SORT keeps lost tracks for 30 frames
            at 30 fps, scaled with the frame rate.
        low_threshold_factor: Weak detections down to ``threshold * low_threshold_factor``
            are used to continue existing tracks.
    """

    def __init__(
            self,
            threshold: float,
            max_gap: int = 3,
            iou_threshold: Optional[float] = None,
            cmc_method: str = 'sparseOptFlow',
            frame_rate: float = 30,
            low_threshold_factor: float = 0.5,
    ):
        if max_gap < 0:
            raise ValueError('max_gap must be >= 0')
        if iou_threshold is None:
            iou_threshold = 0.2
        self.threshold = threshold
        self.low_threshold = threshold * low_threshold_factor
        self.max_gap = max_gap
        self.bot = BoTSORT(
            track_high_thresh=threshold,
            track_low_thresh=self.low_threshold - 1e-6,
            new_track_thresh=threshold,
            match_thresh=1.0 - iou_threshold,
            cmc_method=cmc_method,
            frame_rate=frame_rate or 30,
            fuse_score=False,
        )
        self.records: Dict[int, _FaceRecord] = {}
        self._frame_idx = -1
        self._pending = deque()
        self._confident: Dict[int, np.ndarray] = {}  # frame -> detections above threshold
        self._unused: Dict[int, np.ndarray] = {}  # frame -> weak detections no track used
        self._warps: Dict[int, np.ndarray] = {}  # frame f -> 3x3 transform from frame f-1 to f

    # Camera motion

    def _transform(self, src: int, dst: int) -> np.ndarray:
        """3x3 transform of image coordinates from frame ``src`` to frame ``dst``."""
        m = np.eye(3)
        for f in range(min(src, dst) + 1, max(src, dst) + 1):
            m = self._warps.get(f, np.eye(3)) @ m
        return m if dst >= src else np.linalg.inv(m)

    def _move(self, box: np.ndarray, src: int, dst: int) -> np.ndarray:
        return warp_box(box, self._transform(src, dst))

    # Tracking

    def update(self, dets, frame) -> List[Tuple[int, np.ndarray]]:
        """Add detections and the image of the next frame.

        Args:
            dets: Array of shape (N, 5) with rows (x1, y1, x2, y2, score), as
                returned by CenterFace (run at ``self.low_threshold``).
            frame: The frame image (RGB), used for camera motion compensation.

        Returns:
            List of ``(frame_idx, dets)`` for frames that are now final, in order.
        """
        t = self._frame_idx = self._frame_idx + 1
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        self._confident[t] = dets[dets[:, 4] > self.threshold]

        self.bot.update(dets, frame)
        self._warps[t] = _to3x3(self.bot.last_warp) if t > 0 else np.eye(3)

        used_boxes = []
        new_records = []
        for track in self.bot.tracked_stracks:
            if track.frame_id != self.bot.frame_id:
                continue  # not updated in this frame
            rec = self.records.get(track.track_id)
            if rec is None:
                rec = self.records[track.track_id] = _FaceRecord(t, self.threshold)
                new_records.append(rec)
            rec.add(t, track.det_tlbr, track.score)
            used_boxes.append(track.det_tlbr)
        for track in self.bot.lost_stracks:
            rec = self.records.get(track.track_id)
            if rec is not None:
                rec.preds[t] = track.tlbr  # Kalman prediction including camera motion

        weak = dets[dets[:, 4] <= self.threshold]
        unused = [d for d in weak if not any(np.allclose(d[:4], u) for u in used_boxes)]
        self._unused[t] = np.array(unused).reshape(-1, 5)

        for rec in new_records:
            self._extend_backward(rec)

        self._pending.append(t)
        released = []
        while self._pending and self._pending[0] <= t - self.max_gap:
            f = self._pending.popleft()
            released.append((f, self._finalize(f)))
        self._cleanup()
        return released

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
            ious = [box_iou(expected, d[:4]) for d in unused]
            best = int(np.argmax(ious))
            if ious[best] >= BACKWARD_IOU:
                rec.add(f, unused[best, :4], unused[best, 4])
                self._unused[f] = np.delete(unused, best, axis=0)

    def _box_at(self, rec: _FaceRecord, f: int) -> Optional[Tuple[np.ndarray, float]]:
        """Additional box (beyond the confident detections) of a face in frame ``f``, if any."""
        if f in rec.dets:
            box, score = rec.dets[f]
            if score > self.threshold:
                return None  # already among the confident detections
            return (box, score) if rec.reliable else None
        if not rec.reliable:
            return None
        hold = rec.hold_frames(self.max_gap)
        if f < rec.first_seen:
            # Hold the first box backward, following the camera motion
            if rec.first_seen - f <= hold:
                box, score = rec.dets[rec.first_seen]
                return self._move(box, rec.first_seen, f), score
            return None
        before = [g for g in rec.dets if g < f]
        if not before:
            return None
        prev_f = max(before)
        pbox, pscore = rec.dets[prev_f]
        after = [g for g in rec.dets if g > f]
        if after:
            next_f = min(after)
            if next_f - prev_f - 1 <= self.max_gap:
                # Interpolate between both detections, after moving them to frame f
                nbox, nscore = rec.dets[next_f]
                a, b = self._move(pbox, prev_f, f), self._move(nbox, next_f, f)
                w = (f - prev_f) / (next_f - prev_f)
                return a + w * (b - a), min(pscore, nscore)
        if f - prev_f <= hold:
            # Face lost: use the Kalman prediction (or the last box, moved with the camera)
            box = rec.preds.get(f)
            if box is None:
                box = self._move(pbox, prev_f, f)
            return np.asarray(box, dtype=float), pscore
        return None

    def _finalize(self, f: int) -> np.ndarray:
        out = [list(d) for d in self._confident.pop(f)]
        candidates = []
        for rec in self.records.values():
            res = self._box_at(rec, f)
            if res is not None:
                candidates.append([*res[0], res[1]])
        for cand in sorted(candidates, key=lambda d: d[4], reverse=True):
            if all(box_iou(np.asarray(cand[:4]), np.asarray(k[:4])) <= DUPLICATE_IOU for k in out):
                out.append(cand)
        return np.array(out, dtype=np.float32).reshape(-1, 5)

    def _cleanup(self):
        oldest_needed = self._pending[0] if self._pending else self._frame_idx + 1
        min_frame = oldest_needed - self.max_gap - 1
        for tid in [tid for tid, rec in self.records.items() if rec.last_seen < min_frame]:
            del self.records[tid]
        for rec in self.records.values():
            rec.prune(min_frame)
        for d in (self._unused, self._warps):
            for f in [f for f in d if f < min_frame]:
                del d[f]

    def flush(self) -> List[Tuple[int, np.ndarray]]:
        """Release all remaining frames (call after the last frame)."""
        released = []
        while self._pending:
            f = self._pending.popleft()
            released.append((f, self._finalize(f)))
        self.records = {}
        self._unused = {}
        self._warps = {}
        return released
