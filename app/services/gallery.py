"""The registered people of this site, searchable by face embedding.

The database (SQLite) is the source of truth. This module keeps a copy of
the embeddings in a vector index and rebuilds it only when somebody was
registered, deleted or changed by a sync.

A person registered with several photos has several vectors in the index
(one per photo); a search returns each person once, with their best score.
Set FACIALIQ_USE_ALL_PHOTOS=0 to index only the average of the photos.
"""

import logging
import threading

import numpy as np

from app import settings
from app.database import blob_to_vector, blob_to_vectors, get_connection
from app.services.vectorstore import VectorIndex

logger = logging.getLogger("facialiq")

_lock = threading.Lock()
_state = None  # (index, owner_ids, owner_names, people_count, max_vectors_per_person)


def invalidate():
    """Call after the registered people changed."""
    global _state
    with _lock:
        _state = None


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        return None
    return vector / norm


def _build():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, name, embedding, extra_embeddings FROM identities
            WHERE deleted = 0 AND embedding IS NOT NULL
            ORDER BY id
            """
        ).fetchall()

    with get_connection() as connection:
        home_ids = {r["id"] for r in rows}
        visitor_rows = [
            r for r in connection.execute(
                "SELECT person_id AS id, name, embedding, extra_embeddings FROM visitors ORDER BY person_id"
            ).fetchall()
            if r["id"] not in home_ids
        ]

    ids, names, vectors = [], [], []
    people = 0
    most = 1
    for row in list(rows) + visitor_rows:
        is_visitor = row["id"] not in home_ids
        try:
            own = [blob_to_vector(row["embedding"])]
            if settings.USE_ALL_PHOTOS and row["extra_embeddings"]:
                own = list(blob_to_vectors(row["extra_embeddings"]))
        except ValueError:
            logger.warning("Ignoring unreadable embedding of %s", row["id"])
            continue

        added = 0
        for vector in own:
            vector = _unit(vector)
            if vector is None:
                continue
            ids.append(row["id"])
            names.append(row["name"])
            vectors.append(vector)
            added += 1
        if added:
            if not is_visitor:
                people += 1
            most = max(most, added)

    matrix = np.stack(vectors) if vectors else None
    index = VectorIndex(matrix)
    logger.info(
        "Gallery loaded: %s people, %s vectors (%s)", people, len(ids), index.kind
    )
    return index, ids, names, people, most


def _get():
    global _state
    with _lock:
        if _state is None:
            _state = _build()
        return _state


def size():
    """Number of registered people (not vectors)."""
    return _get()[3]


def vector_count():
    return _get()[0].size


def index_kind():
    return _get()[0].kind


def search(embedding, k=5):
    """Best registered matches, one per person: [{'id', 'name', 'similarity'}, ...]."""
    index, ids, names, _, most = _get()

    # A person can fill several slots, so look at more neighbours, then keep
    # each person's best score.
    hits = index.search(embedding, max(k, 1) * most)
    best = {}
    for pos, score in hits:
        person = ids[pos]
        if person not in best or score > best[person][1]:
            best[person] = (pos, score)

    ranked = sorted(best.values(), key=lambda item: -item[1])[:k]
    return [
        {"id": ids[pos], "name": names[pos], "similarity": score}
        for pos, score in ranked
    ]
