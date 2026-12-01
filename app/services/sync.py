"""Offline-first sync with the cloud.

This computer always works on its own database. Whenever the cloud can be
reached it:

  1. uploads people that were added/deleted here   (dirty = 1)
  2. uploads sightings not yet uploaded            (synced = 0)
  3. downloads people changed on other computers of the same site
  4. downloads sightings made by other computers of the same site

Every step can be repeated safely: the cloud ignores sightings it already
has, and the newest change to a person wins. If the internet drops half-way
nothing is lost; the next round continues where it stopped.
"""

import base64
import json
import logging
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import timedelta

import numpy as np

from app import settings
from app.database import (
    STORAGE_DIR,
    get_connection,
    get_device_id,
    get_meta,
    set_meta,
    vector_to_blob,
)
from app.services import gallery

logger = logging.getLogger("facialiq")

IDENTITY_BATCH = 200
SIGHTING_BATCH = 1000
MAX_ROUNDS = 200  # safety limit per sync so one run cannot go on forever


class SyncOffline(Exception):
    """The cloud could not be reached (no internet, timeout, server down)."""


class SyncError(Exception):
    """The cloud answered, but not with success."""


def configured():
    return bool(settings.CLOUD_URL and settings.DEVICE_KEY)


_run_lock = threading.Lock()
_status_lock = threading.Lock()
_status = {
    "online": None,
    "syncing": False,
    "last_attempt": None,
    "last_success": None,
    "last_error": None,
    "clock_skew_seconds": None,
}


def _set(**values):
    with _status_lock:
        _status.update(values)


# ---- HTTP ----------------------------------------------------------------

def _request(method, path, body=None, timeout=20):
    url = settings.CLOUD_URL + path
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Content-Type": "application/json",
            "X-Device-Key": settings.DEVICE_KEY,
            "X-Device-Id": get_device_id(),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise SyncError("The cloud rejected this computer's key. Check FACIALIQ_DEVICE_KEY.") from exc
        raise SyncError(f"The cloud returned an error ({exc.code}).") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise SyncOffline(f"Cannot reach the cloud: {getattr(exc, 'reason', exc)}") from exc
    except json.JSONDecodeError as exc:
        raise SyncError("The cloud sent an unreadable answer.") from exc


# ---- upload --------------------------------------------------------------

def _push_identities():
    sent = 0
    for _ in range(MAX_ROUNDS):
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT id, name, embedding, updated_at, created_at, deleted,
                       COALESCE(address, '') AS address, COALESCE(remarks, '') AS remarks,
                       person_number, extra_embeddings
                FROM identities WHERE dirty = 1
                ORDER BY updated_at LIMIT ?
                """,
                (IDENTITY_BATCH,),
            ).fetchall()

        if not rows:
            return sent

        payload = [
            {
                "id": r["id"],
                "name": r["name"],
                "embedding": None
                if r["deleted"] or r["embedding"] is None
                else base64.b64encode(r["embedding"]).decode("ascii"),
                "updated_at": r["updated_at"],
                "created_at": r["created_at"],
                "deleted": bool(r["deleted"]),
                "address": r["address"],
                "remarks": r["remarks"],
                "person_number": r["person_number"],
                "extra_embeddings": None
                if r["deleted"] or r["extra_embeddings"] is None
                else base64.b64encode(r["extra_embeddings"]).decode("ascii"),
            }
            for r in rows
        ]
        answer = _request("POST", "/v1/identities/batch", {"identities": payload})
        accepted = set(answer.get("accepted", []))
        conflicts = set(answer.get("conflicts", []))
        rejected = set(answer.get("rejected", []))
        by_id = {r["id"]: r for r in rows}

        done = 0
        with get_connection() as connection:
            # The cloud may have given a person a different number (two
            # computers picked the same one while offline): take the cloud's.
            for person_id, number in (answer.get("numbers") or {}).items():
                if person_id in by_id and isinstance(number, int):
                    connection.execute(
                        "UPDATE identities SET person_number = ? WHERE id = ?",
                        (number, person_id),
                    )
            for person_id in accepted | conflicts | rejected:
                row = by_id.get(person_id)
                if row is None:
                    continue
                status = (
                    "conflict" if person_id in conflicts else "rejected" if person_id in rejected else None
                )
                # Only if it did not change while we were uploading.
                done += connection.execute(
                    "UPDATE identities SET dirty = 0, sync_status = ? WHERE id = ? AND updated_at = ?",
                    (status, person_id, row["updated_at"]),
                ).rowcount

        sent += len(accepted)
        if done == 0:
            raise SyncError("The cloud did not accept any of the people sent.")
    return sent


def _push_sightings():
    sent = 0
    for _ in range(MAX_ROUNDS):
        with get_connection() as connection:
            rows = connection.execute(
                "SELECT id, person_id, seen_at, similarity FROM sightings WHERE synced = 0 "
                "ORDER BY seen_at LIMIT ?",
                (SIGHTING_BATCH,),
            ).fetchall()

        if not rows:
            return sent

        answer = _request(
            "POST",
            "/v1/sightings/batch",
            {
                "sightings": [
                    {"id": r["id"], "person_id": r["person_id"], "seen_at": r["seen_at"], "similarity": r["similarity"]}
                    for r in rows
                ]
            },
            timeout=60,
        )
        accepted = answer.get("accepted", [])
        rejected = answer.get("rejected", [])

        with get_connection() as connection:
            connection.executemany("UPDATE sightings SET synced = 1 WHERE id = ?", [(i,) for i in accepted])
            # 2 = the cloud refused it (impossible time); never retried.
            connection.executemany("UPDATE sightings SET synced = 2 WHERE id = ?", [(i,) for i in rejected])

        sent += len(accepted)
        if not accepted and not rejected:
            raise SyncError("The cloud did not accept any of the sightings sent.")
    return sent


# ---- download ------------------------------------------------------------

def apply_remote_identities(items):
    """Store people received from the cloud. Returns how many changed."""
    changed = 0
    with get_connection() as connection:
        for item in items:
            try:
                remote_updated = settings.parse_utc(item["updated_at"])
                remote_created = settings.iso_utc_ms(settings.parse_utc(item["created_at"]))
                remote_updated_text = settings.iso_utc_ms(remote_updated)
                blob = None
                if not item["deleted"]:
                    vector = np.frombuffer(base64.b64decode(item["embedding"]), dtype="<f4")
                    if vector.shape != (512,) or not np.all(np.isfinite(vector)):
                        raise ValueError("bad embedding")
                    blob = vector_to_blob(vector)

                # The individual photos' vectors. A cloud that does not send
                # the field at all (older version) leaves ours untouched.
                has_extras = "extra_embeddings" in item
                extras_blob = None
                if has_extras and item["extra_embeddings"] and not item["deleted"]:
                    raw = base64.b64decode(item["extra_embeddings"])
                    many = np.frombuffer(raw, dtype="<f4")
                    if (
                        many.size == 0
                        or many.size % 512 != 0
                        or many.size // 512 > settings.MAX_PHOTOS
                        or not np.all(np.isfinite(many))
                    ):
                        raise ValueError("bad photo embeddings")
                    extras_blob = bytes(raw)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping a person from the cloud: %s", exc)
                continue

            remote_number = item.get("person_number")
            if not isinstance(remote_number, int) or isinstance(remote_number, bool) or remote_number < 1:
                remote_number = None  # an older cloud: keep / assign locally

            local = connection.execute(
                "SELECT updated_at FROM identities WHERE id = ?", (item["id"],)
            ).fetchone()

            # A newer change made here is kept and uploaded on the next round.
            if local is not None and settings.parse_utc(local["updated_at"]) >= remote_updated:
                continue

            connection.execute(
                """
                INSERT INTO identities
                    (id, name, image_path, embedding_path, created_at,
                     embedding, site_id, updated_at, deleted, dirty, origin_device, sync_status,
                     address, remarks, person_number, extra_embeddings)
                VALUES (?, ?, '', '', ?, ?, ?, ?, ?, 0, NULL, NULL, ?, ?,
                        COALESCE(?, (SELECT COALESCE(MAX(person_number), 0) + 1 FROM identities)), ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, embedding = excluded.embedding,
                    address = excluded.address, remarks = excluded.remarks,
                    person_number = COALESCE(?, person_number),
                    extra_embeddings = CASE WHEN ? THEN excluded.extra_embeddings
                                            ELSE identities.extra_embeddings END,
                    updated_at = excluded.updated_at, deleted = excluded.deleted,
                    dirty = 0, sync_status = NULL
                """,
                (
                    item["id"], item["name"], remote_created, blob, settings.SITE_ID,
                    remote_updated_text, 1 if item["deleted"] else 0,
                    str(item.get("address") or "")[:300], str(item.get("remarks") or "")[:300],
                    remote_number, extras_blob, remote_number, 1 if has_extras else 0,
                ),
            )
            changed += 1

            if item["deleted"]:
                folder = STORAGE_DIR / item["id"]
                try:
                    if folder.is_dir() and folder.resolve().parent == STORAGE_DIR.resolve():
                        shutil.rmtree(folder)
                except OSError as exc:
                    logger.warning("Could not remove files of %s: %s", item["id"], exc)

    if changed:
        gallery.invalidate()
    return changed


def apply_remote_sightings(items):
    rows = []
    for item in items:
        try:
            rows.append(
                (
                    item["id"],
                    item["person_id"],
                    item["device_id"],
                    settings.SITE_ID,
                    settings.iso_utc(settings.parse_utc(item["seen_at"])),
                    item.get("similarity"),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    with get_connection() as connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO sightings
                (id, person_id, device_id, site_id, seen_at, similarity, synced)
            VALUES (?, ?, ?, ?, ?, ?, 1)
            """,
            rows,
        )
        return connection.total_changes - before


def _pull(path, cursor_key, apply, extra=""):
    total = 0
    with get_connection() as connection:
        cursor = int(get_meta(connection, cursor_key, "0"))

    for _ in range(MAX_ROUNDS):
        answer = _request("GET", f"{path}?since={cursor}{extra}")
        total += apply(answer.get("items", []))
        cursor = int(answer.get("next", cursor))
        with get_connection() as connection:
            set_meta(connection, cursor_key, cursor)
        if not answer.get("more"):
            break
    return total


def _pull_sightings():
    floor = settings.iso_utc(settings.utc_now() - timedelta(days=settings.PULL_DAYS))
    return _pull(
        "/v1/sightings/changes",
        "cursor_sightings",
        apply_remote_sightings,
        extra="&limit=2000&min_seen_at=" + urllib.parse.quote(floor),
    )


# ---- one round -----------------------------------------------------------

def pending_counts():
    with get_connection() as connection:
        sightings = connection.execute("SELECT COUNT(*) FROM sightings WHERE synced = 0").fetchone()[0]
        people = connection.execute("SELECT COUNT(*) FROM identities WHERE dirty = 1").fetchone()[0]
        conflicts = connection.execute(
            "SELECT COUNT(*) FROM identities WHERE sync_status = 'conflict'"
        ).fetchone()[0]
    return {"pending_sightings": sightings, "pending_people": people, "conflicts": conflicts}


_info_sent = None


def computer_info():
    """(branch, address) of this computer. What was typed on the Overview page
    wins over the values in facialiq.env."""
    with get_connection() as connection:
        branch = get_meta(connection, "computer_branch")
        address = get_meta(connection, "computer_address")
    return (
        settings.BRANCH if branch is None else branch,
        settings.COMPUTER_ADDRESS if address is None else address,
    )


def set_computer_info(branch, address):
    """Save this computer's branch and address and tell the cloud soon."""
    global _info_sent
    branch = " ".join(str(branch or "").split())
    address = " ".join(str(address or "").split())
    if len(branch) > 200:
        raise ValueError("Branch must be 200 characters or fewer.")
    if len(address) > 300:
        raise ValueError("Address must be 300 characters or fewer.")
    with get_connection() as connection:
        set_meta(connection, "computer_branch", branch)
        set_meta(connection, "computer_address", address)
    _info_sent = None
    if configured():
        try:
            _send_device_info()  # now, so the cloud shows it at once
        except (SyncOffline, SyncError):
            pass                 # sent with the next sync round
        _wake.set()
    return {"branch": branch, "address": address}


def _send_device_info():
    """Tell the cloud this computer's branch and address (only when they change)."""
    global _info_sent
    info = computer_info()
    if info == _info_sent:
        return
    try:
        _request("POST", "/v1/device/info", {"branch": info[0], "address": info[1]}, timeout=10)
        _info_sent = info
    except SyncError:
        pass  # an older cloud does not know this call; everything else still works


def sync_once():
    """Run one full sync round now. Returns the current status."""
    if not configured():
        return get_status()

    if not _run_lock.acquire(blocking=False):
        return get_status()  # a round is already running

    _set(syncing=True, last_attempt=settings.iso_utc(settings.utc_now()))
    try:
        hello = _request("GET", "/v1/ping", timeout=10)
        skew = (settings.parse_utc(hello["server_time"]) - settings.utc_now()).total_seconds()
        _send_device_info()

        pushed_people = _push_identities()
        pushed_sightings = _push_sightings()
        pulled_people = _pull("/v1/identities/changes", "cursor_identities", apply_remote_identities, "&limit=500")
        pulled_sightings = _pull_sightings()

        _set(
            online=True,
            last_error=None,
            last_success=settings.iso_utc(settings.utc_now()),
            clock_skew_seconds=round(skew),
        )
        if pushed_people or pushed_sightings or pulled_people or pulled_sightings:
            logger.info(
                "Sync: sent %s people / %s sightings, received %s people / %s sightings",
                pushed_people, pushed_sightings, pulled_people, pulled_sightings,
            )
    except SyncOffline as exc:
        _set(online=False, last_error=str(exc))
    except SyncError as exc:
        _set(online=True, last_error=str(exc))
        logger.warning("Sync problem: %s", exc)
    except Exception as exc:  # noqa: BLE001 - never crash the background thread
        _set(online=None, last_error=f"Unexpected sync error: {exc}")
        logger.exception("Unexpected sync error")
    finally:
        _set(syncing=False)
        _run_lock.release()

    return get_status()


def cloud_stats():
    """What the cloud holds for this site, next to what this computer holds."""
    with get_connection() as connection:
        local_people = connection.execute(
            "SELECT COUNT(*) FROM identities WHERE deleted = 0"
        ).fetchone()[0]
        local_sightings = connection.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
    local = {"local_people": local_people, "local_sightings": local_sightings}

    if not configured():
        return {"available": False, "reason": "not_configured", **local}
    try:
        remote = _request("GET", "/v1/stats")
    except SyncOffline as exc:
        return {"available": False, "reason": "offline", "message": str(exc), **local}
    except SyncError as exc:
        reason = "update_cloud" if "(404)" in str(exc) else "error"
        return {"available": False, "reason": reason, "message": str(exc), **local}

    return {
        "available": True,
        "cloud_people": remote.get("people"),
        "cloud_removed": remote.get("removed"),
        "cloud_sightings": remote.get("sightings"),
        "cloud_last_sighting": remote.get("last_sighting"),
        "cloud_devices": remote.get("devices"),
        "cloud_computers": remote.get("computers", []),
        "cloud_people_seen_today": remote.get("people_seen_today"),
        "cloud_people_seen_total": remote.get("people_seen_total"),
        "people_match": remote.get("people") == local_people,
        **local,
    }


def cloud_attendance(day):
    """Attendance of the whole site for a day, merged from every computer, as the cloud has it."""
    if not configured():
        return {"available": False, "reason": "not_configured"}
    try:
        data = _request("GET", "/v1/attendance?day=" + urllib.parse.quote(str(day)))
    except SyncOffline as exc:
        return {"available": False, "reason": "offline", "message": str(exc)}
    except SyncError as exc:
        return {"available": False, "reason": "error", "message": str(exc)}
    if "absent" not in data:  # an older cloud service
        return {"available": False, "reason": "update_cloud",
                "message": "Update the cloud service to see the cloud attendance."}
    return {"available": True, **data}


def get_status():
    with _status_lock:
        state = dict(_status)

    skew = state["clock_skew_seconds"]
    return {
        "configured": configured(),
        "site_id": settings.SITE_ID,
        "branch": computer_info()[0],
        "computer_address": computer_info()[1],
        "device_id": get_device_id(),
        **state,
        "clock_warning": skew is not None and abs(skew) > 120,
        **pending_counts(),
    }


# ---- background thread ---------------------------------------------------

_wake = threading.Event()
_stop = threading.Event()
_thread = None


def _loop():
    delay = 0.0
    while not _stop.is_set():
        _wake.wait(timeout=delay)
        _wake.clear()
        if _stop.is_set():
            break

        state = sync_once()
        failed = state["last_error"] is not None
        # Back off while the cloud is unreachable: 30 s, 60 s ... 5 min.
        delay = min(300.0, max(delay * 2, settings.SYNC_INTERVAL_SECONDS)) if failed else settings.SYNC_INTERVAL_SECONDS


def start_background():
    """Start syncing in the background (does nothing if no cloud is set)."""
    global _thread
    if not configured():
        logger.info("Cloud sync is off (FACIALIQ_CLOUD_URL / FACIALIQ_DEVICE_KEY not set).")
        return
    if settings.CLOUD_URL.startswith("http://") and "localhost" not in settings.CLOUD_URL and "127.0.0.1" not in settings.CLOUD_URL:
        logger.warning("FACIALIQ_CLOUD_URL is not https. Face data would travel unencrypted.")
    if _thread and _thread.is_alive():
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, name="facialiq-sync", daemon=True)
    _thread.start()


def stop_background():
    _stop.set()
    _wake.set()
