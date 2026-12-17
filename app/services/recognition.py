import json
import logging
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from app import settings
from app.services import gallery


logger = logging.getLogger("facialiq")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GALLERY_FILE = PROJECT_ROOT / "embeddings" / "gallery_embeddings.npz"

# Exploratory threshold from your previous LFW evaluation.
# We will calibrate this properly later using a separate validation set.
DEFAULT_THRESHOLD = 0.45

_model = None
_gallery_embeddings = None
_gallery_labels = None


def load_model():
    """Load only the InsightFace model (no gallery files needed)."""
    global _model

    if _model is None:
        # Only the two modules we use: face detection and the ArcFace
        # embedding. buffalo_l also ships landmark and age/gender models that
        # nothing here needs; skipping them saves CPU time on every frame.
        _model = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        _model.prepare(ctx_id=0, det_size=(settings.DET_SIZE, settings.DET_SIZE))

    return _model


def load_recognition_resources():
    """Load InsightFace and the existing embedding gallery."""
    global _gallery_embeddings, _gallery_labels

    load_model()

    if _gallery_embeddings is None and not GALLERY_FILE.exists():
        # The dataset (LFW) gallery is optional. Registered people do not need it.
        # Without it the app starts normally and "Dataset (LFW)" matching is empty.
        logger.warning(
            "Dataset gallery not found (%s). Starting without it; "
            "only registered people can be recognised.",
            GALLERY_FILE,
        )
        _gallery_embeddings = np.zeros((0, 512), dtype=np.float32)
        _gallery_labels = np.array([], dtype=str)

    if _gallery_embeddings is None:
        with np.load(GALLERY_FILE, allow_pickle=False) as data:
            embeddings = data["embeddings"].astype(np.float32)
            labels = data["labels"].astype(str)

        if embeddings.ndim != 2 or embeddings.shape[1] != 512:
            raise ValueError("Expected gallery embeddings with shape (N, 512).")

        if len(embeddings) != len(labels) or len(labels) == 0:
            raise ValueError("Gallery embeddings and labels are inconsistent.")

        # Normalize gallery vectors for cosine similarity.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Gallery contains a zero-length embedding.")

        _gallery_embeddings = embeddings / norms
        _gallery_labels = labels

    return {
        "model": _model,
        "gallery_size": len(_gallery_labels),
    }




def _largest_face(faces):
    return max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
    )


def count_people(faces):
    """How many separate people are in the picture (for registration).

    A face counts when the detector is reasonably sure and it is not tiny.
    Returns 0 when the check is switched off (FACIALIQ_REG_OTHER_FACE_PIXELS=0),
    in which case callers treat the picture as a single person.
    """
    minimum = settings.REG_OTHER_FACE_PIXELS
    if minimum <= 0:
        return 0

    total = 0
    for face in faces:
        x1, y1, x2, y2 = (float(v) for v in face.bbox)
        if float(getattr(face, "det_score", 1.0)) < settings.MIN_DETECTION_SCORE:
            continue
        if min(x2 - x1, y2 - y1) >= minimum:
            total += 1
    return total


MANY_PEOPLE_MESSAGE = (
    "More than one person is in the picture ({n} faces found). "
    "Only one person should be in front of the camera while registering."
)


def check_registration_frame(image):
    """Is this one picture fine to register from? Used for the live warning.

    Returns {"status": "ok" | "no_face" | "multiple" | "poor_quality",
             "people": n, "face_count": n, "message": text}.
    """
    if image is None or image.size == 0:
        raise ValueError("The uploaded image is empty or invalid.")

    model = load_recognition_resources()["model"]
    faces = model.get(image)

    if not faces:
        return {"status": "no_face", "people": 0, "face_count": 0,
                "message": "No face in view. Move into the camera view."}

    people = count_people(faces)
    if people > 1:
        return {"status": "multiple", "people": people, "face_count": len(faces),
                "message": MANY_PEOPLE_MESSAGE.format(n=people)}

    problem = assess_quality(image, _largest_face(faces), allow_turn=True)
    if problem:
        return {"status": "poor_quality", "people": 1, "face_count": len(faces),
                "message": problem["message"]}

    return {"status": "ok", "people": 1, "face_count": len(faces), "message": "One person in view."}


def _unit_embedding(face):
    embedding = np.asarray(face.embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Could not create a valid face embedding.")
    return embedding / norm


QUALITY_MESSAGES = {
    "low_confidence": "The face is not clear. Look at the camera.",
    "too_small": "Move closer to the camera.",
    "turned": "Look straight at the camera.",
    "too_dark": "Too dark. Face the light.",
    "too_bright": "Too bright. Avoid strong light on the face.",
    "too_blurry": "Hold still. The picture is blurry.",
}


def assess_quality(image, face, allow_turn=False):
    """Is this face good enough to match? Returns None when it is.

    Otherwise {"reason": <code>, "message": <what to tell the person>}.
    Cheap: a few array operations on the face box. `allow_turn` skips the
    head-turn check (registration photos from different angles).
    """
    if not settings.QUALITY_CHECK:
        return None

    def bad(reason):
        return {"reason": reason, "message": QUALITY_MESSAGES[reason]}

    if float(face.det_score) < settings.MIN_DETECTION_SCORE:
        return bad("low_confidence")

    x1, y1, x2, y2 = [float(v) for v in face.bbox]
    if min(x2 - x1, y2 - y1) < settings.MIN_FACE_PIXELS:
        return bad("too_small")

    # Head turn from the five landmarks: how far the nose sits from the
    # middle of the eyes, relative to the distance between the eyes.
    kps = getattr(face, "kps", None)
    if not allow_turn and kps is not None and len(kps) >= 3:
        eye_gap = abs(float(kps[1][0]) - float(kps[0][0]))
        if eye_gap > 1:
            middle = (float(kps[0][0]) + float(kps[1][0])) / 2
            if abs(float(kps[2][0]) - middle) / eye_gap > settings.MAX_TURN:
                return bad("turned")

    height, width = image.shape[:2]
    left, right = max(0, int(x1)), min(width, int(x2))
    top, bottom = max(0, int(y1)), min(height, int(y2))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return bad("too_small")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness < settings.MIN_BRIGHTNESS:
        return bad("too_dark")
    if brightness > settings.MAX_BRIGHTNESS:
        return bad("too_bright")

    # Sharpness measured on a fixed-size copy so it does not depend on how
    # large the face is in the picture.
    sharpness = float(cv2.Laplacian(cv2.resize(gray, (96, 96)), cv2.CV_64F).var())
    if sharpness < settings.MIN_SHARPNESS:
        return bad("too_blurry")

    return None


def _is_ambiguous(hits, threshold):
    """True when the best two people both pass and are almost equally close."""
    if len(hits) < 2 or settings.MATCH_MARGIN <= 0:
        return False
    best, second = float(hits[0]["similarity"]), float(hits[1]["similarity"])
    return best >= threshold and second >= threshold and (best - second) < settings.MATCH_MARGIN


AMBIGUOUS_MESSAGE = "Two registered people look very alike. Try again, closer and facing the camera."


def _cloud_visitor(embedding, threshold):
    """An unknown face: ask the cloud (other branches). A match becomes a visitor here."""
    try:
        from app.services import sync  # imported late: sync imports this package too

        return sync.identify_in_cloud(embedding, threshold)
    except Exception:  # noqa: BLE001 - recognition must never fail because of the cloud
        logger.debug("Cloud lookup failed", exc_info=True)
        return None


def match_registered(embedding):
    """Best registered match for a normalised embedding.

    Returns (person_id, name, similarity), or None if nobody is registered.
    """
    best = gallery.search(embedding, 1)
    if not best:
        return None
    return best[0]["id"], best[0]["name"], best[0]["similarity"]


def recognize_image(image, threshold=DEFAULT_THRESHOLD):
    """Recognize faces only against identities registered in FacialIQ."""
    load_recognition_resources()

    if image is None or image.size == 0:
        raise ValueError("The uploaded image is empty or invalid.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0.0 and 1.0.")

    faces = _model.get(image)

    if not faces:
        return {
            "status": "no_face",
            "message": "No face detected in the uploaded image.",
        }

    # Preserve the existing largest-face behavior.
    face = _largest_face(faces)
    embedding = _unit_embedding(face)

    # Product recognition uses registered identities only.
    common = {
        "threshold": threshold,
        "detection_score": round(float(face.det_score), 4),
        "face_count": len(faces),
        # People clearly in view (not tiny background faces). Only the largest
        # face is identified, so with 2 or more the page warns "one at a time".
        "people": max(1, count_people(faces)),
        "bbox": [round(float(v), 2) for v in face.bbox],
    }

    hits = gallery.search(embedding, 2)

    if not hits:
        return {
            **common,
            "status": "unknown",
            "identity": None,
            "source": None,
            "registered_id": None,
            "similarity": None,
            "message": "No identities are registered in FacialIQ.",
        }

    best_similarity = float(hits[0]["similarity"])
    ambiguous = _is_ambiguous(hits, threshold)
    matched = best_similarity >= threshold and not ambiguous

    visitor = None
    if not matched and not ambiguous:
        visitor = _cloud_visitor(embedding, threshold)
        if visitor:
            hits = [{"id": visitor["id"], "name": visitor["name"], "similarity": visitor["similarity"]}]
            best_similarity = visitor["similarity"]
            matched = True

    result = {
        **common,
        "status": "recognized" if matched else "unknown",
        "identity": hits[0]["name"] if matched else None,
        "source": "registered" if matched else None,
        "registered_id": hits[0]["id"] if matched else None,
        "similarity": round(best_similarity, 4),
        **({"visitor": True, "home_branch": visitor["home_branch"]} if visitor else {}),
    }
    if ambiguous:
        result["reason"] = "ambiguous"
        result["message"] = AMBIGUOUS_MESSAGE
    return result


def evaluate_lfw_image(image, threshold=0.45):
    """Evaluate a face against the LFW dataset gallery, not registered users."""
    load_recognition_resources()

    if image is None or image.size == 0:
        raise ValueError("The uploaded image is empty or invalid.")

    faces = _model.get(image)

    if not faces:
        return {
            "status": "no_face",
            "message": "No face detected in the uploaded image.",
        }

    face = _largest_face(faces)
    embedding = _unit_embedding(face)

    # Use the dataset gallery loaded by load_recognition_resources().
    # These variable names must match the actual gallery variables
    # defined in your existing recognition.py file.
    similarities = _gallery_embeddings @ embedding

    if len(similarities) == 0:
        return {
            "status": "empty_gallery",
            "message": "The LFW gallery contains no embeddings.",
        }

    best_index = int(np.argmax(similarities))
    best_similarity = float(similarities[best_index])
    matched = best_similarity >= threshold

    return {
        "status": "matched" if matched else "unknown",
        "identity": str(_gallery_labels[best_index]) if matched else None,
        "best_candidate": str(_gallery_labels[best_index]),
        "similarity": round(best_similarity, 4),
        "threshold": threshold,
        "detection_score": round(float(face.det_score), 4),
        "face_count": len(faces),
    }



def compare_galleries_image(
    image, threshold=DEFAULT_THRESHOLD, mode="both", enforce_quality=False
):
    """Compare one detected face against the selected recognition gallery.

    With `enforce_quality` a poor frame (too small, blurry, dark, turned)
    is not matched; the answer says what to fix instead.
    """
    load_recognition_resources()

    if image is None or image.size == 0:
        raise ValueError("The uploaded image is empty or invalid.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0.0 and 1.0.")

    if mode not in {"registered", "lfw", "both"}:
        raise ValueError("Mode must be registered, lfw, or both.")

    faces = _model.get(image)

    if not faces:
        return {
            "status": "no_face",
            "identity": None,
            "source": None,
            "similarity": None,
            "threshold": threshold,
            "face_count": 0,
            "candidates": [],
            "message": "No face detected in the uploaded image.",
        }

    # Keep the existing largest-face behavior.
    face = _largest_face(faces)

    common = {
        "mode": mode,
        "threshold": float(threshold),
        "detection_score": round(float(face.det_score), 4),
        "face_count": len(faces),
        # People clearly in view (not tiny background faces). Only the largest
        # face is identified, so with 2 or more the page warns "one at a time".
        "people": max(1, count_people(faces)),
        "bbox": [round(float(v), 2) for v in face.bbox],
    }

    if enforce_quality:
        problem = assess_quality(image, face)
        if problem:
            return {
                **common,
                "status": "poor_quality",
                "identity": None,
                "source": None,
                "registered_id": None,
                "similarity": None,
                "candidates": [],
                "quality": problem,
                "message": problem["message"],
            }

    embedding = _unit_embedding(face)

    # Top matches from each selected gallery, then the best five overall.
    pool = []
    registered_hits = []

    if mode in {"registered", "both"}:
        registered_hits = gallery.search(embedding, 5)
        for hit in registered_hits:
            pool.append({
                "identity": hit["name"],
                "source": "registered",
                "registered_id": hit["id"],
                "score": hit["similarity"],
            })

    if mode in {"lfw", "both"} and len(_gallery_embeddings):
        lfw_scores = _gallery_embeddings @ embedding
        for index in np.argsort(lfw_scores)[::-1][:5]:
            pool.append({
                "identity": str(_gallery_labels[index]),
                "source": "lfw",
                "registered_id": None,
                "score": float(lfw_scores[index]),
            })

    if not pool:
        return {
            **common,
            "status": "unknown",
            "identity": None,
            "source": None,
            "registered_id": None,
            "similarity": None,
            "candidates": [],
            "message": "The selected gallery contains no usable embeddings.",
        }

    pool.sort(key=lambda item: item["score"], reverse=True)

    candidates = []
    for item in pool[:5]:
        candidates.append({
            "identity": item["identity"],
            "source": item["source"],
            "registered_id": item["registered_id"],
            "similarity": round(item["score"], 4),
            "accepted": bool(item["score"] >= threshold),
        })

    best = candidates[0]
    matched = best["similarity"] >= threshold

    # Two registered people almost equally close: refuse rather than guess.
    ambiguous = (
        matched
        and best["source"] == "registered"
        and _is_ambiguous(registered_hits, threshold)
    )
    if ambiguous:
        matched = False

    visitor = None
    if not matched and not ambiguous and mode in {"registered", "both"}:
        visitor = _cloud_visitor(embedding, threshold)
        if visitor:
            best = {
                "identity": visitor["name"], "source": "registered", "registered_id": visitor["id"],
                "similarity": round(visitor["similarity"], 4), "accepted": True,
            }
            candidates.insert(0, best)
            matched = True

    return {
        **({"visitor": True, "home_branch": visitor["home_branch"]} if visitor else {}),
        **common,
        "status": "recognized" if matched else "unknown",
        "identity": best["identity"] if matched else None,
        "source": best["source"] if matched else None,
        "registered_id": (
            best["registered_id"]
            if matched and best["source"] == "registered"
            else None
        ),
        "similarity": best["similarity"],
        "candidates": candidates,
        **({"reason": "ambiguous"} if ambiguous else {}),
        "message": (
            AMBIGUOUS_MESSAGE
            if ambiguous
            else "A candidate passed the selected threshold."
            if matched
            else "No candidate passed the selected threshold."
        ),
    }
