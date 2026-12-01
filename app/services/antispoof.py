"""Passive anti-spoofing: is this a real face or a picture of a face?

Two small trained networks (MiniFASNetV2 and MiniFASNetV1SE, from the
open-source Silent-Face-Anti-Spoofing project, Apache-2.0) look at the face
and its surroundings and judge printed photos and phone/tablet screens.
Their answers are averaged.

The model files live in  models/anti_spoof/  next to the `app` folder. If
they are missing they are downloaded once from GitHub and checked against a
fixed SHA-256 so a tampered file is refused.
"""

import hashlib
import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app import settings


logger = logging.getLogger("facialiq")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "anti_spoof"
BASE_URL = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/"

# (file name, face-crop scale, SHA-256)
MODELS = [
    (
        "MiniFASNetV2.onnx",
        2.7,
        "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
    ),
    (
        "MiniFASNetV1SE.onnx",
        4.0,
        "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676",
    ),
]

# Average "real" probability needed to call a face real (0..1).
# Raise it to be stricter, lower it if real people are rejected.
# FACIALIQ_STRICT_ANTISPOOF=1 raises the default to 0.80.
REAL_THRESHOLD = float(
    os.getenv("FACIALIQ_REAL_THRESHOLD", "0.80" if settings.STRICT_ANTISPOOF else "0.60")
)

_sessions = None
_lock = threading.Lock()
_error = None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_file(name, expected):
    path = MODEL_DIR / name

    if path.is_file() and _sha256(path) == expected:
        return path

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading anti-spoofing model %s", name)
    temp = path.with_suffix(".part")

    with urllib.request.urlopen(BASE_URL + name, timeout=60) as response, open(temp, "wb") as out:
        out.write(response.read())

    if _sha256(temp) != expected:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"{name} failed its integrity check.")

    temp.replace(path)
    return path


def load():
    """Load both models once. Returns True when ready, False otherwise."""
    global _sessions, _error

    with _lock:
        if _sessions is not None:
            return True

        try:
            loaded = []
            for name, scale, expected in MODELS:
                path = _ensure_file(name, expected)
                session = ort.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
                loaded.append((session, scale))
            _sessions = loaded
            _error = None
            return True
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            _error = str(exc)
            logger.error("Anti-spoofing models unavailable: %s", exc)
            return False


def ready():
    """True once the models are loaded (cheap; never downloads)."""
    return _sessions is not None


def last_error():
    return _error


def _crop(image, bbox, scale, size=80):
    """Crop around the face (with context) the way the models were trained."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)

    scale = min((height - 1) / box_h, (width - 1) / box_w, scale)
    new_w, new_h = box_w * scale, box_h * scale
    cx, cy = x1 + box_w / 2, y1 + box_h / 2

    left = max(0, int(cx - new_w / 2))
    top = max(0, int(cy - new_h / 2))
    right = min(width - 1, int(cx + new_w / 2))
    bottom = min(height - 1, int(cy + new_h / 2))

    return cv2.resize(image[top : bottom + 1, left : right + 1], (size, size))


def _softmax(values):
    exp = np.exp(values - np.max(values))
    return exp / exp.sum()


def check(image, bbox):
    """Judge one face. `bbox` is [x1, y1, x2, y2] in image pixels.

    Returns {"real": bool, "score": float 0..1}. Raises RuntimeError if the
    models could not be loaded.
    """
    if not load():
        raise RuntimeError(_error or "Anti-spoofing models are not available.")

    probabilities = []
    for session, scale in _sessions:
        crop = _crop(image, bbox, scale).astype(np.float32)  # BGR, 0..255
        tensor = np.transpose(crop, (2, 0, 1))[None]
        logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
        probabilities.append(float(_softmax(logits)[1]))  # class 1 = real

    score = float(np.mean(probabilities))
    return {"real": score >= REAL_THRESHOLD, "score": round(score, 4)}
