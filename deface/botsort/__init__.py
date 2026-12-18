"""BoT-SORT multi-object tracker, ported for deface.

Ported from the reference implementation of BoT-SORT by Nir Aharon et al.
(https://github.com/NirAharon/BoT-SORT, commit 2519854, MIT license, see the
LICENSE file in this directory):

    N. Aharon, R. Orfaig, B.-Z. Bobrovsky. BoT-SORT: Robust Associations
    Multi-Pedestrian Tracking. arXiv:2206.14651, 2022.

Changes compared with the original code:

- The FastReID appearance model (``with_reid``) was removed. It is trained to
  re-identify whole persons, not faces, and needs PyTorch.
- ``lap`` and ``cython_bbox`` were replaced with scipy and numpy, so no extra
  compiled dependencies are needed.
- Deprecated numpy aliases (``np.float``) were replaced.
- Settings are passed as keyword arguments instead of an ``argparse`` object.
- ``fuse_score`` (multiplying the IoU with the detection score in the first
  association step) is configurable and off by default, because CenterFace
  scores are much lower than those of the YOLOX detector BoT-SORT was tuned for.
- Camera motion compensation: the file-based mode and debug plotting were
  removed, frames are expected in RGB, and failure cases (no features found)
  fall back to an identity transform instead of printing warnings. The ECC
  mode now updates its reference frame and rescales the translation after
  downscaling, which the original code did not do. Implausible estimates
  (scale outside 0.5-2 or a shift of more than half the frame, which the ORB
  mode can produce on blurred frames) are replaced with the identity transform.
- Support for 360 degree video in equirectangular projection: a custom camera
  motion compensation object can be passed (deface uses a 3D camera rotation
  estimate, see ``deface.equirect.SphericalGMC``), and with ``wrap_width``
  box overlaps and Kalman filter updates take the wrap-around at the left and
  right edge of the frame into account.
- Each track remembers the detection it was last updated with
  (``STrack.det_tlbr``), and the tracker exposes the last camera motion
  estimate (``BoTSORT.last_warp``) so that deface can use them for gap filling.
"""

from deface.botsort.bot_sort import BoTSORT, STrack
from deface.botsort.basetrack import TrackState

__all__ = ['BoTSORT', 'STrack', 'TrackState']
