"""Colour comparison of image regions, used to check whether a face that the
detector lost is still at the same place (see ``BotSortFaceTracker``)."""

from typing import Optional

import cv2
import numpy as np

# Size (in pixels, per side) to which regions are scaled before comparing them.
# Small enough to ignore noise and compression artifacts, large enough to keep
# the rough layout of a face (hair, skin, background at the sides).
PATCH_SIZE = 12

# A region is only compared if at least this part of it is inside the frame
MIN_VISIBLE = 0.6


def crop_patch(frame: np.ndarray, box, wrap: bool = False, size: int = PATCH_SIZE) -> Optional[np.ndarray]:
    """The image region inside ``box`` (x1, y1, x2, y2), scaled to ``size`` x ``size`` pixels.

    With ``wrap=True`` (360 degree frames), the region may extend beyond the left
    and right edge of the frame and continues on the other side.

    Returns None if the box is too small or mostly outside the frame.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    cy1, cy2 = max(y1, 0), min(y2, h)
    if wrap:
        if x2 - x1 >= w:
            return None
        xs = np.arange(x1, x2) % w
        visible_w = x2 - x1
    else:
        cx1, cx2 = max(x1, 0), min(x2, w)
        xs = np.arange(cx1, cx2)
        visible_w = cx2 - cx1
    if cy2 - cy1 < 2 or visible_w < 2:
        return None
    if (cy2 - cy1) * visible_w < MIN_VISIBLE * (y2 - y1) * (x2 - x1):
        return None
    region = frame[cy1:cy2][:, xs]
    return cv2.resize(region, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def color_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute colour difference between two patches, from 0 (equal) to 1."""
    return float(np.mean(np.abs(a - b)) / 255.0)
