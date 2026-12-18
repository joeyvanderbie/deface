"""Lightweight face tracking across video frames.

The tracker links per-frame face detections into tracks so that faces which
are briefly missed by the detector (motion blur, head turns, occlusion, ...)
are still anonymized. It works on detections only and needs no extra
dependencies besides numpy.

The following mechanisms are combined:

1. **Association with a distance gate.** Detections are matched to existing
   tracks by bounding box overlap (IoU) with the track's predicted or last
   known position, or by the distance between box centers relative to the
   face size. A pair that passes neither test is never matched, so different
   faces are not mixed up. Motion is estimated over several detections so that
   box jitter does not break tracks.
2. **Low-confidence matching.** The detector is expected to run with a lower
   threshold than the user-facing one. Detections with a score below the
   normal threshold are only accepted if they continue an existing track;
   new tracks always require a detection above the normal threshold.
3. **Reliability check.** Weak detections and filled-in boxes are only used
   for tracks that were confidently detected in at least ``MIN_HITS`` frames
   and in at least ``MIN_HIT_RATIO`` of the frames they span. Flickering false
   positives are therefore not extended, while confident detections are
   always used, as without tracking.
4. **Gap filling with a look-ahead buffer.** Frames are released with a delay
   of ``max_gap`` frames. If a track is missed for up to ``max_gap`` frames and
   then found again, the box is linearly interpolated for the missed frames.
   If a track is not found again, its last known box is held for a number of
   frames that grows with the number of detections (at most ``hold_frames``).
   Interpolated and held boxes get a safety margin that grows with the
   distance to the nearest detection.
5. **Backward tracking.** When a new track starts, unused weak detections in
   the buffered earlier frames are linked to it, and its first box is held
   backward, so that faces at the start of a video or entering the picture are
   masked from the first frames on.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

# Interpolated / held boxes overlapping a kept box by more than this are dropped
DUPLICATE_IOU = 0.3
# A track is only trusted (its weak detections used and its boxes interpolated or
# held) if it has at least MIN_HITS confident detections, in at least MIN_HIT_RATIO
# of the frames it spans. False positives typically flicker: they are confidently
# detected in a few frames only and are otherwise kept alive by weak detections.
MIN_HITS = 2
MIN_HIT_RATIO = 0.5
# Number of recent observations used to estimate a track's velocity
VELOCITY_WINDOW = 5
# Maximum assumed face speed per frame, relative to the face size
MAX_SPEED = 0.5
# Estimated boxes (interpolated, predicted or held, not detected) are enlarged by
# this fraction of their size per frame of distance to the nearest detection of
# the face, up to MAX_MARGIN, because their position is uncertain
MARGIN_PER_FRAME = 0.1
MAX_MARGIN = 0.5


def expand_box(box: np.ndarray, frames_from_detection: int) -> np.ndarray:
    """Enlarge an estimated box around its center by the safety margin for its distance to a detection."""
    factor = 1.0 + min(MAX_MARGIN, MARGIN_PER_FRAME * max(0, frames_from_detection))
    box = np.asarray(box[:4], dtype=np.float64)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) / 2 * factor, (box[3] - box[1]) / 2 * factor
    return np.array([cx - hw, cy - hh, cx + hw, cy + hh])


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

    def __init__(self, track_id: int, frame_idx: int, box: np.ndarray, score: float, threshold: float):
        self.id = track_id
        self.threshold = threshold
        # frame index -> (box, score)
        self.observations: Dict[int, Tuple[np.ndarray, float]] = {}
        self.first_seen = frame_idx
        self.last_seen = frame_idx
        self.last_confident = frame_idx
        self.hits = 0  # number of confident detections (score >= threshold)
        self.detections = 0  # number of detections (any score), not reduced by pruning
        self.add(frame_idx, box, score)

    def add(self, frame_idx: int, box: np.ndarray, score: float):
        if frame_idx not in self.observations:
            self.detections += 1
        self.observations[frame_idx] = (box, score)
        self.first_seen = min(self.first_seen, frame_idx)
        self.last_seen = max(self.last_seen, frame_idx)
        if score >= self.threshold:
            self.hits += 1
            self.last_confident = max(self.last_confident, frame_idx)

    @property
    def reliable(self) -> bool:
        span = self.last_seen - self.first_seen + 1
        return self.hits >= MIN_HITS and self.hits / span >= MIN_HIT_RATIO

    def velocity(self, backward: bool = False) -> np.ndarray:
        """Per-frame box velocity (center motion only, size kept constant).

        Estimated by a least squares fit over the most recent observations (or the
        earliest ones if ``backward``), which is much less sensitive to box jitter
        than the difference of two observations. The speed is capped at
        ``MAX_SPEED`` times the face size per frame.
        """
        frames = sorted(self.observations)
        frames = frames[:VELOCITY_WINDOW] if backward else frames[-VELOCITY_WINDOW:]
        if len(frames) < 2:
            return np.zeros(4)
        t = np.array(frames, dtype=np.float64)
        boxes = np.array([self.observations[f][0] for f in frames])
        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
        tc = t - t.mean()
        v = (tc[:, None] * (centers - centers.mean(axis=0))).sum(axis=0) / (tc ** 2).sum()
        size = np.sqrt(max(1e-6, np.mean((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))))
        v = np.clip(v, -MAX_SPEED * size, MAX_SPEED * size)
        return np.array([v[0], v[1], v[0], v[1]])

    def anchor(self, frame_idx: int) -> np.ndarray:
        """The observed box closest in time to ``frame_idx`` (last box, or first box when looking backward)."""
        f = self.first_seen if frame_idx < self.first_seen else self.last_seen
        return self.observations[f][0]

    def predict(self, frame_idx: int) -> np.ndarray:
        """Predicted box at ``frame_idx`` assuming constant velocity (works in both directions)."""
        if frame_idx < self.first_seen:
            return self.anchor(frame_idx) + self.velocity(backward=True) * (frame_idx - self.first_seen)
        return self.anchor(frame_idx) + self.velocity() * (frame_idx - self.last_seen)

    def hold_frames(self, hold_limit: int) -> int:
        """How many frames a box may be held: longer for faces that were detected more often."""
        return min(hold_limit, self.hits)

    def box_at(self, frame_idx: int, max_gap: int, hold_limit: Optional[int] = None) -> Optional[Tuple[np.ndarray, float]]:
        """Box for ``frame_idx``: observed, interpolated or held. None if the track does not cover it.

        Interpolated and held boxes are enlarged by a safety margin (see ``expand_box``).
        """
        if hold_limit is None:
            hold_limit = max_gap
        obs = self.observations.get(frame_idx)
        if obs is not None and obs[1] >= self.threshold:
            # Confident detections are always used, as without tracking
            return obs
        if not self.reliable:
            # Possibly a false positive: do not add anything beyond its confident detections
            return None
        if obs is not None:
            return obs
        if frame_idx < self.first_seen:
            # Face is detected later: hold its first box backward
            if self.first_seen - frame_idx <= self.hold_frames(hold_limit):
                box, score = self.observations[self.first_seen]
                return expand_box(box, self.first_seen - frame_idx), score
            return None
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
                box = pbox + t * (nbox - pbox)
                return expand_box(box, min(frame_idx - prev_f, next_f - frame_idx)), min(pscore, nscore)
            return None
        if frame_idx - prev_f <= self.hold_frames(hold_limit):
            # Track was not found again: hold the last known box
            box, score = self.observations[prev_f]
            return expand_box(box, frame_idx - prev_f), score
        return None

    def prune(self, min_frame: int):
        """Forget observations older than ``min_frame`` (always keeps the newest ones)."""
        frames = sorted(self.observations)
        for f in frames[:-VELOCITY_WINDOW]:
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
        hold_frames: Maximum number of frames a face is still masked after (or
            before) it was last (or first) detected. Defaults to ``max_gap``.
        min_detections: Faces detected in fewer frames than this (counting the
            look-ahead buffer) are dropped as false positives
            (``--tracking-min-detections``). 1 keeps every detection.
    """

    def __init__(
            self,
            threshold: float,
            max_gap: int = 60,
            iou_threshold: float = 0.3,
            max_center_distance: float = 0.5,
            low_threshold_factor: float = 0.5,
            hold_frames: Optional[int] = None,
            min_detections: int = 2,
    ):
        if max_gap < 0:
            raise ValueError('max_gap must be >= 0')
        self.min_detections = max(1, min_detections)
        self.threshold = threshold
        self.low_threshold = threshold * low_threshold_factor
        self.max_gap = max_gap
        self.hold_limit = max_gap if hold_frames is None else hold_frames
        self.iou_threshold = iou_threshold
        self.max_center_distance = max_center_distance
        self.tracks: List[Track] = []
        self._next_id = 0
        self._frame_idx = -1  # index of the most recently pushed frame
        self._pending = deque()  # indices of frames not yet released
        # frame index -> low-confidence detections that no track used (yet), for pending frames
        self._unused: Dict[int, np.ndarray] = {}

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

    def _track_similarity(self, track: Track, det_box: np.ndarray, frame_idx: int) -> Optional[float]:
        """Best similarity of a detection to the track's predicted or nearest observed box."""
        if frame_idx < track.first_seen:
            elapsed = track.first_seen - frame_idx
        else:
            elapsed = frame_idx - track.last_seen
        sims = [self._similarity(box, det_box, elapsed) for box in (track.predict(frame_idx), track.anchor(frame_idx))]
        sims = [x for x in sims if x is not None]
        return max(sims) if sims else None

    def _match(self, tracks: List[Track], dets: np.ndarray, frame_idx: int):
        """Greedy matching, best pairs first. Returns (matches, unmatched track idxs, unmatched det idxs)."""
        candidates = []
        for ti, track in enumerate(tracks):
            for di, det in enumerate(dets):
                sim = self._track_similarity(track, det[:4], frame_idx)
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

        # Stage 2: low-confidence detections may only continue remaining tracks, and
        # cannot keep a track alive on their own for longer than max_gap + 1 frames
        remaining = [active[i] for i in unmatched_t if frame_idx - active[i].last_confident <= self.max_gap + 1]
        matches_low, _, unmatched_low = self._match(remaining, low, frame_idx)
        for ti, di in matches_low:
            remaining[ti].add(frame_idx, low[di, :4], float(low[di, 4]))
        self._unused[frame_idx] = low[unmatched_low]

        # Confident detections without a track start a new one
        for di in unmatched_d:
            track = Track(self._next_id, frame_idx, high[di, :4], float(high[di, 4]), self.threshold)
            self._next_id += 1
            self._extend_backward(track, frame_idx)
            self.tracks.append(track)

    def _extend_backward(self, track: Track, frame_idx: int):
        """Backward tracking: link unused low-confidence detections in buffered earlier frames to a new track."""
        if not self._pending:
            return
        for f in range(frame_idx - 1, self._pending[0] - 1, -1):
            if track.first_seen - f - 1 > self.max_gap:
                break
            low = self._unused.get(f)
            if low is None or len(low) == 0:
                continue
            sims = [self._track_similarity(track, d[:4], f) for d in low]
            valid = [(sim, i) for i, sim in enumerate(sims) if sim is not None]
            if not valid:
                continue
            _, best = max(valid)
            track.add(f, low[best, :4], float(low[best, 4]))
            self._unused[f] = np.delete(low, best, axis=0)

    def _finalize(self, frame_idx: int) -> np.ndarray:
        observed, filled = [], []
        for track in self.tracks:
            if track.detections < self.min_detections:
                continue  # detected in a single frame only: probably a false positive
            res = track.box_at(frame_idx, self.max_gap, self.hold_limit)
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
        # A track can affect frames up to last_seen + max(max_gap, hold_limit), which
        # are released max_gap frames later.
        keep = self.max_gap + max(self.max_gap, self.hold_limit)
        self.tracks = [t for t in self.tracks if self._frame_idx - t.last_seen <= keep]
        oldest_needed = self._pending[0] if self._pending else self._frame_idx + 1
        for t in self.tracks:
            t.prune(oldest_needed - max(self.max_gap + 1, self.hold_limit))
        for f in [f for f in self._unused if f < oldest_needed]:
            del self._unused[f]

    def update(self, dets, frame=None) -> List[Tuple[int, np.ndarray]]:
        """Add detections for the next frame.

        Args:
            dets: Array of shape (N, 5) with rows (x1, y1, x2, y2, score),
                as returned by CenterFace (run at ``self.low_threshold``).
            frame: The frame image. Not used by this tracker; accepted for
                compatibility with :class:`deface.tracking_botsort.BotSortFaceTracker`.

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
        self._unused = {}
        return released
