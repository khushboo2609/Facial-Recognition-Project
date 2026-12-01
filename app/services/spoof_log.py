"""Record and list spoof attempts (a registered face judged fake).

Stored on this computer only. One entry per person per interval, so a phone
held up for a minute does not fill the table.
"""

import threading
import time
import uuid

from app import settings
from app.database import get_connection, get_device_id

_lock = threading.Lock()
_last_logged = {}  # person_id -> monotonic time


def log_attempt(result):
    """Store a spoof attempt for the person in this recognition result."""
    person_id = result.get("registered_id")
    if not person_id:
        return False

    now = time.monotonic()
    with _lock:
        last = _last_logged.get(person_id)
        if last is not None and now - last < settings.SIGHTING_MIN_INTERVAL_SECONDS:
            return False
        _last_logged[person_id] = now
        for key in [k for k, t in _last_logged.items() if now - t > 600]:
            del _last_logged[key]

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO spoof_events
                (id, seen_at, site_id, device_id, person_id, person_name, similarity, real_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uuid.uuid4().hex,
                settings.iso_utc(settings.utc_now()),
                settings.SITE_ID,
                get_device_id(),
                person_id,
                result.get("identity"),
                result.get("similarity"),
                (result.get("liveness") or {}).get("score"),
            ),
        )
    return True


def list_attempts(limit=100):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT seen_at, person_id, person_name, similarity, real_score
            FROM spoof_events ORDER BY seen_at DESC LIMIT ?
            """,
            (max(1, min(int(limit), 1000)),),
        ).fetchall()
        total = connection.execute("SELECT COUNT(*) FROM spoof_events").fetchone()[0]

    return {
        "total": total,
        "attempts": [
            {
                "seen_at": row["seen_at"],
                "local_time": settings.to_local_iso(row["seen_at"]),
                "person_id": row["person_id"],
                "person_name": row["person_name"],
                "similarity": row["similarity"],
                "real_score": row["real_score"],
            }
            for row in rows
        ],
    }
