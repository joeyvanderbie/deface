"""Person (body) detection with YOLOX, used to keep tracking faces that the
face detector loses (see ``BotSortFaceTracker`` with ``use_bodies=True``).

The models are the official YOLOX ONNX exports (Apache-2.0 license,
https://github.com/Megvii-BaseDetection/YOLOX), trained on COCO. They are
downloaded on first use to the cache directory (``DEFACE_CACHE``, or
``~/.cache/deface``) and checked against their SHA-256 hash.
"""

import hashlib
import os
import shutil
import ssl
import subprocess
import urllib.request
from typing import List, Optional

import cv2
import numpy as np

from deface.equirect import PerspectiveView, wrap_nms

_RELEASE = 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/'
MODELS = {
    # name: (file, sha256, size in MB)
    'nano': ('yolox_nano.onnx', 'c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d', 4),
    'tiny': ('yolox_tiny.onnx', '427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7', 20),
    's': ('yolox_s.onnx', 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063', 36),
}
PERSON_CLASS = 0  # COCO class index of 'person'
NMS_IOU = 0.45


def cache_dir() -> str:
    if os.environ.get('DEFACE_CACHE'):
        return os.environ['DEFACE_CACHE']
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'deface')


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def model_path(model: str) -> str:
    """Path of a body detection model: a model name from ``MODELS`` (downloaded if
    needed) or the path of an ONNX file."""
    if model not in MODELS:
        if os.path.isfile(model):
            return model
        raise ValueError(f'Unknown body model "{model}": use one of {", ".join(MODELS)} or the path of an ONNX file')
    fname, sha, size = MODELS[model]
    path = os.path.join(cache_dir(), fname)
    if os.path.isfile(path) and _sha256(path) == sha:
        return path
    os.makedirs(cache_dir(), exist_ok=True)
    print(f'Downloading body detection model {fname} ({size} MB) to {cache_dir()} ...')
    tmp = path + '.part'
    _download(_RELEASE + fname, tmp, path)
    if _sha256(tmp) != sha:
        os.remove(tmp)
        raise RuntimeError(f'Download of {fname} failed (checksum mismatch)')
    os.replace(tmp, path)
    return path


def _download(url: str, dest: str, final_path: str):
    """Download ``url`` to ``dest``.

    Python's own HTTPS certificate check fails on some systems (e.g. Python from
    python.org on macOS, before running its "Install Certificates" script). Then
    the certificates of the ``certifi`` package are used if it is installed, or
    else the system's ``curl``, which uses the system certificates. The file is
    checked against its SHA-256 hash afterwards in any case.
    """
    errors = []
    contexts = [None]
    try:
        import certifi
        contexts.append(ssl.create_default_context(cafile=certifi.where()))
    except ImportError:
        pass
    for context in contexts:
        try:
            with urllib.request.urlopen(url, context=context) as response, open(dest, 'wb') as f:
                shutil.copyfileobj(response, f)
            return
        except Exception as e:  # e.g. certificate verification failed
            errors.append(e)
    curl = shutil.which('curl')
    if curl is not None:
        if subprocess.run([curl, '-fsSL', '-o', dest, url]).returncode == 0:
            return
        errors.append('curl failed')
    if os.path.exists(dest):
        os.remove(dest)
    raise RuntimeError(
        f'Could not download {url}: {errors[0]}\n'
        f'Download the file yourself (e.g. in a web browser) and save it as {final_path}, '
        f'or pass its path with --body-model. (On macOS with Python from python.org, running '
        f'"Install Certificates.command" in the Python folder under /Applications fixes the '
        f'certificate error.)')


class BodyDetector:
    """Detects persons in an RGB image. ``__call__`` returns an (N, 5) array of
    (x1, y1, x2, y2, score) boxes."""

    def __init__(self, model: str = 'tiny', backend: str = 'auto'):
        path = model_path(model)
        self.sess = self.net = None
        if backend in ('auto', 'onnxrt'):
            try:
                import onnxruntime
                available = onnxruntime.get_available_providers()
                providers = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider')
                             if p in available] or available
                self.sess = onnxruntime.InferenceSession(path, providers=providers)
                inp = self.sess.get_inputs()[0]
                self.input_name = inp.name
                self.size = int(inp.shape[2])
            except ImportError:
                if backend == 'onnxrt':
                    raise
        if self.sess is None:
            self.net = cv2.dnn.readNetFromONNX(path)
            self.size = 640 if os.path.basename(path).startswith('yolox_s') else 416
        self._grid = self._make_grid(self.size)

    @staticmethod
    def _make_grid(size: int):
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = size // stride
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def __call__(self, img: np.ndarray, threshold: float = 0.1) -> np.ndarray:
        h, w = img.shape[:2]
        s = self.size
        r = min(s / h, s / w)
        resized = cv2.resize(img[:, :, ::-1], (max(1, int(round(w * r))), max(1, int(round(h * r)))),
                             interpolation=cv2.INTER_LINEAR)
        padded = np.full((s, s, 3), 114, np.uint8)  # YOLOX letterbox: BGR, top-left aligned, gray padding
        padded[:resized.shape[0], :resized.shape[1]] = resized
        x = padded.transpose(2, 0, 1)[None].astype(np.float32)
        if self.sess is not None:
            out = self.sess.run(None, {self.input_name: x})[0][0]
        else:
            self.net.setInput(x)
            out = self.net.forward()[0]
        grid, strides = self._grid
        xy = (out[:, :2] + grid) * strides
        wh = np.exp(out[:, 2:4]) * strides
        scores = out[:, 4] * out[:, 5 + PERSON_CLASS]
        keep = scores > threshold
        if not keep.any():
            return np.zeros((0, 5), np.float32)
        xy, wh, scores = xy[keep], wh[keep], scores[keep]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1) / r
        idx = cv2.dnn.NMSBoxes(np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]].tolist(),
                               scores.tolist(), threshold, NMS_IOU)
        idx = np.array(idx).reshape(-1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        return np.c_[boxes[idx], scores[idx]].astype(np.float32).reshape(-1, 5)


def body_views(width: int, height: int) -> List[PerspectiveView]:
    """Perspective views for body detection in equirectangular frames: 8 views
    around the horizon and 4 views 55 degrees down (people are rarely above the
    camera)."""
    size = int(np.ceil(width / np.pi / 32) * 32)
    fov = np.pi / 2
    views = [PerspectiveView(np.radians(y), 0.0, fov, size, width, height) for y in range(0, 360, 45)]
    views += [PerspectiveView(np.radians(y), np.radians(-55), fov, size, width, height) for y in range(45, 360, 90)]
    return views


class EquirectBodyDetector:
    """Detects persons in an equirectangular frame by running ``BodyDetector`` on
    perspective views. Persons cut off by the left or right edge of a view are
    skipped there: the neighbouring views overlap by half and show them completely."""

    def __init__(self, detector: BodyDetector, width: int, height: int,
                 views: Optional[List[PerspectiveView]] = None):
        self.detector = detector
        self.width, self.height = width, height
        self.views = body_views(width, height) if views is None else views

    def __call__(self, frame: np.ndarray, threshold: float = 0.1) -> np.ndarray:
        all_dets = []
        for view in self.views:
            dets = self.detector(view.render(frame), threshold)
            edge = 0.01 * view.size
            for d in dets:
                if d[0] <= edge or d[2] >= view.size - edge:
                    continue
                all_dets.append([*view.box_to_equirect(d[:4]), d[4]])
        if not all_dets:
            return np.zeros((0, 5), np.float32)
        return wrap_nms(np.array(all_dets, dtype=np.float64), self.width, NMS_IOU).astype(np.float32)
