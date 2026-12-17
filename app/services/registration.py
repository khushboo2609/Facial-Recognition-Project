import logging
import re
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np

from app import settings
from app.database import (
    STORAGE_DIR,
    branch_count,
    current_branch,
    get_connection,
    get_device_id,
    list_database_identities,
    stored_path,
    vector_to_blob,
    vectors_to_blob,
)
from app.services import gallery
from app.services.recognition import (
    MANY_PEOPLE_MESSAGE,
    _largest_face,
    _unit_embedding,
    assess_quality,
    count_people,
    load_recognition_resources,
)


logger = logging.getLogger("facialiq")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _safe_id(name):
    """Create a filesystem-safe prefix for an identity ID."""
    base = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        name.strip(),
    ).strip("_")

    if not base:
        raise ValueError("Name must contain letters or numbers.")

    return base[:30]


MAX_TEXT = 300


def _clean_text(value, label):
    """Plain text only: no control characters, trimmed, length-limited."""
    text = "".join(ch for ch in str(value or "") if ch == " " or ch.isprintable()).strip()
    if len(text) > MAX_TEXT:
        raise ValueError(f"{label} must be at most {MAX_TEXT} characters.")
    return text


def list_registered():
    """Return identity details without exposing private storage paths."""
    return [
        {
            "id": item["id"],
            "number": item["person_number"],
            "photos": item["photos"],
            "name": item["name"],
            "address": item["address"],
            "remarks": item["remarks"],
            "home_branch": item["home_branch"],
        }
        for item in list_database_identities()
    ]


def get_remarks(person_id):
    """The greeting / remarks text and number of one person."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT remarks, person_number FROM identities WHERE id = ? AND deleted = 0",
            (person_id,),
        ).fetchone()
        if row is None:  # a person of another branch kept in the visitor folder
            row = connection.execute(
                "SELECT remarks, person_number FROM visitors WHERE person_id = ?", (person_id,)
            ).fetchone()
    if row is None:
        return {"remarks": "", "number": None}
    return {"remarks": row["remarks"] or "", "number": row["person_number"]}


def update_details(person_id, address=None, remarks=None):
    """Change a person's address and/or remarks. None = leave as it is."""
    new_address = None if address is None else _clean_text(address, "Address")
    new_remarks = None if remarks is None else _clean_text(remarks, "Remarks")

    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, COALESCE(address, '') AS address, COALESCE(remarks, '') AS remarks "
            "FROM identities WHERE lower(id) = lower(?) AND deleted = 0",
            (person_id,),
        ).fetchone()
        if row is None:
            raise KeyError("Registered identity not found.")

        final_address = row["address"] if new_address is None else new_address
        final_remarks = row["remarks"] if new_remarks is None else new_remarks
        connection.execute(
            """
            UPDATE identities
            SET address = ?, remarks = ?, dirty = 1, updated_at = ?, origin_device = ?
            WHERE id = ?
            """,
            (final_address, final_remarks, settings.iso_utc_ms(), get_device_id(), row["id"]),
        )

    return {
        "message": "Details saved.",
        "id": row["id"],
        "address": final_address,
        "remarks": final_remarks,
    }


def create_identity(name, embedding, image=None, address="", remarks="", extras=None, images=None):
    """Store a new person: embedding in the database, optional face photo(s) on disk.

    `embedding` is the main vector (the average of the photos when there are
    several). `extras` are the individual photos' vectors; `images` the photos.

    The id is the name plus a random part, so two computers can never create
    the same id. A face that already matches a registered person is refused
    (the same name is fine: two different people can share a name).
    """
    if not name or not name.strip():
        raise ValueError("Name is required.")

    clean_name = name.strip()
    prefix = _safe_id(clean_name)
    clean_address = _clean_text(address, "Address")
    clean_remarks = _clean_text(remarks, "Remarks")

    home_branch = current_branch()
    if home_branch and branch_count(home_branch) >= settings.BRANCH_CAPACITY:
        raise ValueError(
            f"The {home_branch} branch already has {settings.BRANCH_CAPACITY} registered people, "
            "which is its limit. Remove someone first."
        )

    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(embedding)
    if embedding.shape != (512,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Could not create a valid face embedding.")
    embedding = embedding / norm

    extra_blob = None
    if extras is not None and len(extras) > 1:
        cleaned = []
        for vector in extras:
            vector = np.asarray(vector, dtype=np.float32).reshape(-1)
            n = np.linalg.norm(vector)
            if vector.shape != (512,) or not np.isfinite(n) or n == 0:
                raise ValueError("Could not create a valid face embedding.")
            cleaned.append(vector / n)
        extra_blob = vectors_to_blob(cleaned[: settings.MAX_PHOTOS])

    closest = gallery.search(embedding, 1)
    if closest and closest[0]["similarity"] >= settings.DUPLICATE_FACE_SIMILARITY:
        raise ValueError(
            f"This face already looks registered as '{closest[0]['name']}'."
        )

    person_id = f"{prefix}_{uuid.uuid4().hex}"
    device_id = get_device_id()
    person_dir = STORAGE_DIR / person_id
    image_path = embedding_path = ""

    try:
        if image is not None:
            STORAGE_DIR.mkdir(parents=True, exist_ok=True)
            person_dir.mkdir(parents=False, exist_ok=False)
            if not cv2.imwrite(str(person_dir / "face.jpg"), image):
                raise ValueError("Could not save the face image.")
            for number, extra_image in enumerate(images or [], start=1):
                if extra_image is not image:
                    cv2.imwrite(str(person_dir / f"face_{number}.jpg"), extra_image)
            np.save(person_dir / "embedding.npy", embedding)  # backup copy
            image_path = stored_path(person_dir / "face.jpg")
            embedding_path = stored_path(person_dir / "embedding.npy")

        now = settings.iso_utc_ms()
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO identities (
                    id, name, image_path, embedding_path, created_at,
                    embedding, site_id, updated_at, deleted, dirty, origin_device,
                    address, remarks, person_number, extra_embeddings, home_branch
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?, ?, ?,
                        (SELECT COALESCE(MAX(person_number), 0) + 1 FROM identities), ?, ?)
                """,
                (
                    person_id, clean_name, image_path, embedding_path, now,
                    vector_to_blob(embedding), settings.SITE_ID, now, device_id,
                    clean_address, clean_remarks, extra_blob, home_branch or None,
                ),
            )
    except Exception:
        # Remove files created by this attempt if registration fails.
        shutil.rmtree(person_dir, ignore_errors=True)
        raise

    gallery.invalidate()

    with get_connection() as connection:
        number = connection.execute(
            "SELECT person_number FROM identities WHERE id = ?", (person_id,)
        ).fetchone()[0]

    return {
        "message": "Identity registered successfully.",
        "id": person_id,
        "number": number,
        "name": clean_name,
        "address": clean_address,
        "remarks": clean_remarks,
        "photos": 1 if extra_blob is None else len(extras[: settings.MAX_PHOTOS]),
    }


def register_person(name, image, address="", remarks=""):
    """Register a person from one photo (largest face)."""
    return register_person_photos(name, [image], address, remarks)


def register_person_photos(name, images, address="", remarks=""):
    """Register a person from 1 to 5 photos taken from different angles.

    Every photo must show a clear face. Their embeddings are averaged into one
    main vector (what the cloud stores); each photo's own vector is kept too,
    so recognition can match whichever angle the camera sees.
    """
    if not name or not name.strip():
        raise ValueError("Name is required.")

    images = [im for im in (images or []) if im is not None and im.size > 0]
    if not images:
        raise ValueError("The uploaded image is empty or invalid.")
    if len(images) > settings.MAX_PHOTOS:
        raise ValueError(f"At most {settings.MAX_PHOTOS} photos can be used.")

    model = load_recognition_resources()["model"]

    embeddings = []
    for number, image in enumerate(images, start=1):
        label = f"Photo {number}: " if len(images) > 1 else ""
        faces = model.get(image)

        if not faces:
            raise ValueError(label + "No face detected. Try a clearer face image.")

        # One person per photo: with two people in view the "largest face"
        # could be the wrong one, or someone already registered.
        people = count_people(faces)
        if people > 1:
            raise ValueError(label + MANY_PEOPLE_MESSAGE.format(n=people))

        face = _largest_face(faces)

        # A stored face should be a good one: it is what everyone is matched
        # against. Turned heads are fine here: different angles are the point.
        problem = assess_quality(image, face, allow_turn=len(images) > 1)
        if problem:
            raise ValueError(
                label + "This photo is not good enough to register. " + problem["message"]
            )

        embeddings.append(_unit_embedding(face))

    return create_identity_from_embeddings(name, embeddings, images, address, remarks)


def combine_embeddings(embeddings):
    """Average of several photos' vectors, after checking they are one person."""
    matrix = np.stack([np.asarray(e, dtype=np.float32) for e in embeddings])
    mean = matrix.mean(axis=0)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Could not combine the photos.")
    mean = mean / norm

    # Each photo is compared with the average of all the OTHER photos, so one
    # photo of a different person cannot hide inside the average.
    if len(matrix) > 1:
        for number, vector in enumerate(matrix, start=1):
            others = np.delete(matrix, number - 1, axis=0).mean(axis=0)
            n = np.linalg.norm(others)
            if n == 0 or float(vector @ (others / n)) < settings.PHOTO_CONSISTENCY:
                raise ValueError(
                    f"Photo {number} does not look like the same person as the others. "
                    "Take all photos of one person."
                )
    return mean


def create_identity_from_embeddings(name, embeddings, images, address="", remarks=""):
    mean = combine_embeddings(embeddings)
    return create_identity(
        name,
        mean,
        images[0],
        address,
        remarks,
        extras=embeddings if len(embeddings) > 1 else None,
        images=images,
    )


def delete_person(person_id):
    """Delete a person.

    The row stays as a "tombstone" (name kept for attendance history, the
    embedding removed) so the deletion also reaches the other computers and
    the cloud. The face photo is deleted from this computer.
    """
    with get_connection() as connection:
        person = connection.execute(
            "SELECT id FROM identities WHERE lower(id) = lower(?) AND deleted = 0",
            (person_id,),
        ).fetchone()

        if person is None:
            raise KeyError("Registered identity not found.")

        actual_id = person["id"]
        connection.execute(
            """
            UPDATE identities
            SET deleted = 1, embedding = NULL, extra_embeddings = NULL, address = '', remarks = '',
                dirty = 1, updated_at = ?, origin_device = ?
            WHERE id = ?
            """,
            (settings.iso_utc_ms(), get_device_id(), actual_id),
        )

    gallery.invalidate()

    person_dir = STORAGE_DIR / actual_id
    try:
        if person_dir.exists() and person_dir.resolve().parent == STORAGE_DIR.resolve():
            shutil.rmtree(person_dir)
    except OSError as exc:
        logger.warning("Could not remove files of %s: %s", actual_id, exc)

    return {
        "message": "Identity deleted successfully.",
        "id": actual_id,
    }
