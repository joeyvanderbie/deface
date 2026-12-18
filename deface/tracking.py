"""Lightweight face tracking across video frames.

The tracker links per-frame face detections into tracks so that faces which
are briefly missed by the detector (motion blur, head turns, occlusion, ...)
are still anonymized. It works on detections only and needs no extra
dependencies besides numpy.

Three mechanisms are combined:

1. **Association with a distance gate.** Detections are matched to existing
   tracks by bounding box overlap (IoU) with the track's predicted position,
   or by the distance between box centers relative to the face size. A pair
   that passes neither test is never matched, so different faces are not mixed
   up.
2. **Low-confidence matching.** The detector is expected to run with a lower
   threshold than the user-facing one. Detections with a score below the
   normal threshold are only accepted if they continue an existing track;
   new tracks always require a detection above the normal threshold.
3. **Gap filling with a look-ahead buffer.** Frames are released with a delay
   of ``max_gap`` frames. If a track is missed for up to ``max_gap`` frames and
   then found again, the box is linearly interpolated for the missed frames.
   If a track is not found again, its last known box is held for up to
   ``max_gap`` frames.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

# Interpolated / held boxes overlapping a kept box by more than this are dropped
DUPLICATE_IOU = 0.3


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boxes in (x1, y1, x2, y2) format."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def normalized_center_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between box centers divided by the mean face size of both boxes."""
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    size_a = np.sqrt(max(1e-6, (a[2] - a[0]) * (a[3] - a[1])))
    size_b = np.sqrt(max(1e-6, (b[2] - b[0]) * (b[3] - b[1])))
    return float(np.linalg.norm(ca - cb) / ((size_a + size_b) / 2))


class Track:
    """A single tracked face: its observed boxes, indexed by frame number."""

    def __init__(self, track_id: int, frame_idx: int, box: np.ndarray, score: float):
        self.id = track_id
        # frame index -> (box, score)
        self.observations: Dict[int, Tuple[np.ndarray, float]] = {frame_idx: (box, score)}
        self.last_seen = frame_idx

    def add(self, frame_idx: int, box: np.ndarray, score: float):
        self.observations[frame_idx] = (box, score)
        self.last_seen = frame_idx

    def velocity(self) -> np.ndarray:
        """Per-frame box velocity estimated from the two most recent observations."""
        frames = sorted(self.observations)
        if len(frames) < 2:
            return np.zeros(4)
        f1, f2 = frames[-2], frames[-1]
        return (self.observations[f2][0] - self.observations[f1][0]) / (f2 - f1)

    def predict(self, frame_idx: int) -> np.ndarray:
        """Predicted box at ``frame_idx`` assuming constant velocity."""
        last_box = self.observations[self.last_seen][0]
        return last_box + self.velocity() * (frame_idx - self.last_seen)

    def box_at(self, frame_idx: int, max_gap: int) -> Optional[Tuple[np.ndarray, float]]:
        """Box for ``frame_idx``: observed, interpolated or held. None if the track does not cover it."""
        if frame_idx in self.observations:
            return self.observations[frame_idx]
        before = [f for f in self.observations if f < frame_idx]
        if not before:
            return None
        prev_f = max(before)
        after = [f for f in self.observations if f > frame_idx]
        if after:
            next_f = min(after)
            if next_f - prev_f - 1 <= max_gap:
                # Fill the gap by linear interpolation between both observations
                (pbox, pscore), (nbox, nscore) = self.observations[prev_f], self.observations[next_f]
                t = (frame_idx - prev_f) / (next_f - prev_f)
                return pbox + t * (nbox - pbox), min(pscore, nscore)
            return None
        if frame_idx - prev_f <= max_gap:
            # Track was not found again: hold the last known box
            return self.observations[prev_f]
        return None

    def prune(self, min_frame: int):
        """Forget observations older than ``min_frame`` (always keeps the two newest ones)."""
        frames = sorted(self.observations)
        for f in frames[:-2]:
            if f < min_frame:
                del self.observations[f]


class FaceTracker:
    """Associates detections over frames and fills detection gaps.

    Usage::

        tracker = FaceTracker(threshold=0.2, max_gap=3)
        for frame in frames:
            dets, _ = centerface(frame, threshold=tracker.low_threshold)
            for frame_idx, final_dets in tracker.update(dets):
                ...  # anonymize the frame with index frame_idx
        for frame_idx, final_dets in tracker.flush():
            ...

    Frames are released in order with a delay of ``max_gap`` frames, so the
    caller has to buffer up to ``max_gap + 1`` frames.

    Args:
        threshold: Score a detection needs to start a new track.
        max_gap: Maximum number of consecutive frames a face may be missed
            and still be filled in (``--tracking-frames``).
        iou_threshold: Minimum IoU between a detection and a track's predicted
            box for them to be considered the same face.
        max_center_distance: Alternatively, the maximum distance between box
            centers relative to the face size for them to be considered the
            same face. It is widened by sqrt(n) when the face has not been
            seen for n frames.
        low_threshold_factor: The detector should run at
            ``threshold * low_threshold_factor``; detections between that and
            ``threshold`` are only used to continue existing tracks.
    """

    def __init__(
            self,
            threshold: float,
            max_gap: int = 3,
            iou_threshold: float = 0.3,
            max_center_distance: float = 0.5,
            low_threshold_factor: float = 0.5,
    ):
        if max_gap < 0:
            raise ValueError('max_gap must be >= 0')
        self.threshold = threshold
        self.low_threshold = threshold * low_threshold_factor
        self.max_gap = max_gap
        self.iou_threshold = iou_threshold
        self.max_center_distance = max_center_distance
        self.tracks: List[Track] = []
        self._next_id = 0
        self._frame_idx = -1  # index of the most recently pushed frame
        self._pending = deque()  # indices of frames not yet released

    def _similarity(self, track_box: np.ndarray, det_box: np.ndarray, elapsed: int) -> Optional[float]:
        """Matching score in [0, 1], or None if the pair fails the distance gate.

        ``elapsed`` is the number of frames since the track was last seen; the
        allowed center distance grows with it, since the prediction gets less
        certain the longer a face has been missed.
        """
        iou = box_iou(track_box, det_box)
        dist = normalized_center_distance(track_box, det_box)
        max_dist = self.max_center_distance * np.sqrt(max(1, elapsed))
        if iou < self.iou_threshold and dist > max_dist:
            return None
        return max(iou, 1.0 - dist / max_dist)

    def _match(self, tracks: List[Track], dets: np.ndarray, frame_idx: int):
        """Greedy matching, best pairs first. Returns (matches, unmatched track idxs, unmatched det idxs)."""
        candidates = []
        for ti, track in enumerate(tracks):
            pred = track.predict(frame_idx)
            elapsed = frame_idx - track.last_seen
            for di, det in enumerate(dets):
                sim = self._similarity(pred, det[:4], elapsed)
                if sim is not None:
                    candidates.append((sim, ti, di))
        candidates.sort(key=lambda c: c[0], reverse=True)
        used_t, used_d, matches = set(), set(), []
        for _, ti, di in candidates:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di))
        unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
        unmatched_d = [i for i in range(len(dets)) if i not in used_d]
        return matches, unmatched_t, unmatched_d

    def _associate(self, dets: np.ndarray, frame_idx: int):
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        active = [t for t in self.tracks if frame_idx - t.last_seen - 1 <= self.max_gap]
        high = dets[dets[:, 4] >= self.threshold]
        low = dets[dets[:, 4] < self.threshold]

        # Stage 1: confident detections
        matches, unmatched_t, unmatched_d = self._match(active, high, frame_idx)
        for ti, di in matches:
            active[ti].add(frame_idx, high[di, :4], float(high[di, 4]))

        # Stage 2: low-confidence detections may only continue remaining tracks
        remaining = [active[i] for i in unmatched_t]
        matches_low, _, _ = self._match(remaining, low, frame_idx)
        for ti, di in matches_low:
            remaining[ti].add(frame_idx, low[di, :4], float(low[di, 4]))

        # Confident detections without a track start a new one
        for di in unmatched_d:
            self.tracks.append(Track(self._next_id, frame_idx, high[di, :4], float(high[di, 4])))
            self._next_id += 1

    def _finalize(self, frame_idx: int) -> np.ndarray:
        observed, filled = [], []
        for track in self.tracks:
            res = track.box_at(frame_idx, self.max_gap)
            if res is not None:
                box, score = res
                (observed if frame_idx in track.observations else filled).append([*box, score])
        # Drop interpolated / held boxes that cover a face which already has a box in
        # this frame (e.g. when a face was picked up again by a new track).
        out = list(observed)
        for cand in sorted(filled, key=lambda d: d[4], reverse=True):
            if all(box_iou(np.asarray(cand[:4]), np.asarray(k[:4])) <= DUPLICATE_IOU for k in out):
                out.append(cand)
        return np.array(out, dtype=np.float32).reshape(-1, 5)

    def _cleanup(self):
        # A track can affect frames up to last_seen + max_gap, which are released
        # once frame last_seen + 2 * max_gap has been pushed.
        self.tracks = [t for t in self.tracks if self._frame_idx - t.last_seen <= 2 * self.max_gap]
        oldest_needed = self._pending[0] if self._pending else self._frame_idx + 1
        for t in self.tracks:
            t.prune(oldest_needed - self.max_gap - 1)

    def update(self, dets) -> List[Tuple[int, np.ndarray]]:
        """Add detections for the next frame.

        Args:
            dets: Array of shape (N, 5) with rows (x1, y1, x2, y2, score),
                as returned by CenterFace (run at ``self.low_threshold``).

        Returns:
            List of ``(frame_idx, dets)`` for frames that are now final, in
            order. ``frame_idx`` counts pushed frames starting at 0.
        """
        self._frame_idx += 1
        self._associate(dets, self._frame_idx)
        self._pending.append(self._frame_idx)
        released = []
        while self._pending and self._pending[0] <= self._frame_idx - self.max_gap:
            f = self._pending.popleft()
            released.append((f, self._finalize(f)))
        self._cleanup()
        return released

    def flush(self) -> List[Tuple[int, np.ndarray]]:
        """Release all remaining frames (call after the last frame)."""
        released = []
        while self._pending:
            f = self._pending.popleft()
            released.append((f, self._finalize(f)))
        self.tracks = []
        return released
