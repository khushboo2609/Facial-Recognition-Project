"""Attendance gate: only a real, live face may mark attendance.

Every frame is checked by the anti-spoofing models (see antispoof.py). A
registered person must also look real in several frames IN A ROW before
attendance is written, so one lucky frame cannot slip a photo through. A
single fake-looking frame resets the count.

Set FACIALIQ_REQUIRE_LIVENESS=0 to switch the check off (not recommended).

Limit: no software check is perfect. A very good photo/screen or a mask can
still fool a camera-only system; a depth or infrared camera is stronger.
"""

import os
import threading
import time

from app import settings
from app.services import antispoof


REQUIRED = os.getenv("FACIALIQ_REQUIRE_LIVENESS", "1").strip() != "0"

# Real-looking frames in a row (about 1.5 s apart on the Live page).
# Strict mode (FACIALIQ_STRICT_ANTISPOOF=1) asks for 4 instead of 2.
FRAMES_REQUIRED = int(
    os.getenv("FACIALIQ_FRAMES_REQUIRED", "4" if settings.STRICT_ANTISPOOF else "2")
)
# The count restarts if the person was not seen for this long.
STREAK_GAP_SECONDS = 8.0

_streaks = {}  # person_id -> (count, last_time)
_lock = threading.Lock()


def check_face(image, bbox):
    """Run the models on the face. Never raises: failures become 'unavailable'."""
    try:
        verdict = antispoof.check(image, bbox)
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "message": str(exc)}

    return {"status": "real" if verdict["real"] else "spoof", "score": verdict["score"]}


def gate(result, now=None):
    """Decide whether attendance may be marked for this recognition result.

    Returns None when it may; otherwise a dict that becomes the
    `attendance` field of the response.
    """
    now = time.monotonic() if now is None else now
    person_id = result.get("registered_id")

    # Not a registered person: nothing to gate, mark_from_result ignores it.
    if result.get("status") != "recognized" or not person_id:
        return None

    check = result.get("liveness") or {"status": "unavailable", "message": "No liveness result."}

    if check["status"] == "unavailable":
        with _lock:
            _streaks.pop(person_id, None)
        return {
            "status": "antispoof_unavailable",
            "message": "Anti-spoofing models could not be loaded: " + check.get("message", ""),
        }

    if check["status"] == "spoof":
        with _lock:
            _streaks.pop(person_id, None)
        return {"status": "spoof_suspected", "score": check.get("score")}

    with _lock:
        count, last = _streaks.get(person_id, (0, now))
        count = count + 1 if now - last <= STREAK_GAP_SECONDS else 1
        _streaks[person_id] = (count, now)
        # Keep the table small.
        for key in [k for k, (_, t) in _streaks.items() if now - t > 600]:
            del _streaks[key]

    if count < FRAMES_REQUIRED:
        return {"status": "verifying", "streak": count, "needed": FRAMES_REQUIRED}

    return None
