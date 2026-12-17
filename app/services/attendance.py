"""Daily attendance, worked out from "sightings".

A sighting is one row saying "person X was seen at time T by computer D".
Sightings are only ever added, never edited, so the data of many computers
can be merged by taking the union (each sighting has a unique id). First
seen, last seen, visits and hours worked are calculated from the sightings.

Only identities registered in FacialIQ can be seen. Dataset (LFW) matches
and unknown faces are never logged. Times are stored in UTC and shown in
the site's time zone (see settings.py).

Hours worked = last seen minus first seen. It includes breaks in between.
"""

import csv
import io
import threading
import uuid
from datetime import date, datetime, timedelta, timezone

from app import settings
from app.database import current_place, get_connection, get_device_id


# Seen again after at least this many seconds counts as a new "visit".
VISIT_GAP_SECONDS = 300

# A face must score at least this similarity to mark attendance. This is
# deliberately stricter than the default recognition threshold (0.45) so a
# borderline match cannot mark the wrong person present.
ATTENDANCE_MIN_SIMILARITY = 0.50

_last_logged = {}  # person_id -> time of the last stored sighting
_lock = threading.Lock()
_device_id = None


def _device():
    global _device_id
    if _device_id is None:
        _device_id = get_device_id()
    return _device_id


def worked_seconds(first_seen, last_seen):
    """Seconds between the first and last sighting (never negative)."""
    try:
        delta = datetime.fromisoformat(last_seen.replace("Z", "+00:00")) - datetime.fromisoformat(
            first_seen.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError):
        return 0
    return max(0, int(delta.total_seconds()))


def format_duration(seconds):
    """3725 -> '1h 02m'. Under an hour -> '12m'."""
    minutes = int(seconds) // 60
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def _clean_day(value):
    """Return a YYYY-MM-DD string, or raise ValueError."""
    if value is None:
        return settings.local_today().isoformat()
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError("Date must look like 2026-11-12.") from exc


def _as_utc(moment):
    if moment is None:
        return settings.utc_now()
    if moment.tzinfo is None:  # a naive time is local time at the site
        return settings.local_to_utc(moment)
    return moment.astimezone(timezone.utc).replace(microsecond=0)


def _aggregate(connection, start_utc, end_utc, person_id=None):
    """First/last sighting and visit count per person between two UTC times."""
    query = f"""
        WITH s AS (
            SELECT person_id, seen_at,
                   CAST(strftime('%s', seen_at) AS INTEGER)
                   - LAG(CAST(strftime('%s', seen_at) AS INTEGER))
                         OVER (PARTITION BY person_id ORDER BY seen_at) AS gap
            FROM sightings
            WHERE seen_at >= ? AND seen_at < ?
            {"AND person_id = ?" if person_id else ""}
        )
        SELECT person_id,
               MIN(seen_at) AS first_seen,
               MAX(seen_at) AS last_seen,
               1 + COALESCE(SUM(CASE WHEN gap >= ? THEN 1 ELSE 0 END), 0) AS visits
        FROM s
        GROUP BY person_id
        ORDER BY first_seen, person_id
    """
    params = [start_utc, end_utc] + ([person_id] if person_id else []) + [VISIT_GAP_SECONDS]
    return connection.execute(query, params).fetchall()


def _places(connection, start_utc, end_utc):
    """person id -> the places (branch, address) where the person was seen in the window."""
    found = {}
    for row in connection.execute(
        "SELECT person_id, place_branch, place_address, MAX(place_computer) AS computer, COUNT(*) AS n, "
        "MIN(seen_at) AS first_seen, MAX(seen_at) AS last_seen FROM sightings "
        "WHERE seen_at >= ? AND seen_at < ? "
        "GROUP BY person_id, place_branch, place_address ORDER BY first_seen",
        (start_utc, end_utc),
    ):
        found.setdefault(row["person_id"], []).append(
            {
                "branch": row["place_branch"],
                "address": row["place_address"],
                "computer": row["computer"] or "",
                "count": row["n"],
                "first_seen": settings.to_local_iso(row["first_seen"]),
                "last_seen": settings.to_local_iso(row["last_seen"]),
            }
        )
    return found


def _place_text(places):
    return "; ".join(
        " ".join(part for part in (p["branch"] or "Unknown place", f"({p['address']})" if p["address"] else "") if part)
        for p in places
    )


def _details(connection, person_ids):
    """name, number, address and remarks of each person id."""
    details = {}
    ids = list(person_ids)
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        marks = ",".join("?" * len(chunk))
        for row in connection.execute(
            f"SELECT id, name, person_number, COALESCE(address, '') AS address, "
            f"COALESCE(remarks, '') AS remarks, COALESCE(home_branch, '') AS home_branch "
            f"FROM identities WHERE id IN ({marks})",
            chunk,
        ):
            details[row["id"]] = {
                "name": row["name"],
                "number": row["person_number"],
                "address": row["address"],
                "remarks": row["remarks"],
                "home_branch": row["home_branch"],
                "visitor": False,
            }
        # People of other branches kept in the visitor folder, or only known by id.
        missing = [p for p in chunk if p not in details]
        if missing:
            vmarks = ",".join("?" * len(missing))
            for row in connection.execute(
                f"SELECT person_id, name, person_number, COALESCE(address, '') AS address, "
                f"COALESCE(remarks, '') AS remarks, COALESCE(home_branch, '') AS home_branch "
                f"FROM visitors WHERE person_id IN ({vmarks})",
                missing,
            ):
                details[row["person_id"]] = {
                    "name": row["name"], "number": row["person_number"], "address": row["address"],
                    "remarks": row["remarks"], "home_branch": row["home_branch"], "visitor": True,
                }
            gone = [p for p in missing if p not in details]
            if gone:
                gmarks = ",".join("?" * len(gone))
                for row in connection.execute(
                    f"SELECT person_id, name, person_number, COALESCE(home_branch, '') AS home_branch "
                    f"FROM visitor_names WHERE person_id IN ({gmarks})",
                    gone,
                ):  # a visitor that was removed from the visitor folder
                    details[row["person_id"]] = {
                        "name": row["name"], "number": row["person_number"], "address": "",
                        "remarks": "", "home_branch": row["home_branch"], "visitor": True,
                    }
            for pid in missing:
                if pid not in details:  # never downloaded here
                    details[pid] = {"name": pid.rsplit("_", 1)[0] or pid, "number": None, "address": "",
                                    "remarks": "", "home_branch": "", "visitor": True}
    return details


def _row_to_dict(row, detail):
    detail = detail or {}
    first = settings.to_local_iso(row["first_seen"])
    last = settings.to_local_iso(row["last_seen"])
    seconds = worked_seconds(first, last)
    return {
        "person_id": row["person_id"],
        "number": detail.get("number"),
        "name": detail.get("name") or row["person_id"],
        "address": detail.get("address", ""),
        "remarks": detail.get("remarks", ""),
        "home_branch": detail.get("home_branch", ""),
        "visitor": bool(detail.get("visitor", False)),
        "first_seen": first,
        "last_seen": last,
        "visits": row["visits"],
        "seconds": seconds,
        "hours": round(seconds / 3600, 2),
        "duration": format_duration(seconds),
    }


def log_sighting(person_id, now=None, similarity=None):
    """Record that a registered person was seen now.

    Returns a dict whose status is "checked_in" (first time today)
    or "updated" (already seen today; last_seen refreshed).

    The same person is stored at most once per SIGHTING_MIN_INTERVAL_SECONDS
    so a person standing in front of the camera does not fill the database.
    """
    moment = _as_utc(now)
    local_day = settings.to_local_iso(settings.iso_utc(moment))[:10]
    start, end = settings.local_day_bounds(local_day)

    with get_connection() as connection:
        person = connection.execute(
            "SELECT id, name, person_number, COALESCE(address, '') AS address, "
            "COALESCE(remarks, '') AS remarks FROM identities WHERE id = ? AND deleted = 0",
            (person_id,),
        ).fetchone()

        visitor = False
        if person is None:
            person = connection.execute(
                "SELECT person_id AS id, name, person_number, COALESCE(address, '') AS address, "
                "COALESCE(remarks, '') AS remarks, COALESCE(home_branch, '') AS home_branch "
                "FROM visitors WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            visitor = True
        if person is None:
            raise KeyError("Registered identity not found.")
        if visitor:
            connection.execute(
                "UPDATE visitors SET last_seen = ?, hits = hits + 1 WHERE person_id = ?",
                (settings.iso_utc(moment), person["id"]),
            )

        had_earlier = connection.execute(
            "SELECT 1 FROM sightings WHERE person_id = ? AND seen_at >= ? AND seen_at < ? LIMIT 1",
            (person["id"], start, end),
        ).fetchone()

        with _lock:
            last = _last_logged.get(person["id"])
            throttled = (
                last is not None
                and abs((moment - last).total_seconds()) < settings.SIGHTING_MIN_INTERVAL_SECONDS
                and had_earlier is not None
            )
            if not throttled:
                _last_logged[person["id"]] = moment

        if not throttled:
            place_branch, place_address = current_place()
            connection.execute(
                """
                INSERT INTO sightings
                    (id, person_id, device_id, site_id, seen_at, similarity, synced,
                     place_branch, place_address)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    person["id"],
                    _device(),
                    settings.SITE_ID,
                    settings.iso_utc(moment),
                    None if similarity is None else float(similarity),
                    place_branch,
                    place_address,
                ),
            )

        row = _aggregate(connection, start, end, person["id"])[0]

    summary = _row_to_dict(
        row,
        {
            "name": person["name"],
            "number": person["person_number"],
            "address": person["address"],
            "remarks": person["remarks"],
            "visitor": visitor,
            "home_branch": person["home_branch"] if visitor else "",
        },
    )
    return {
        "status": "updated" if had_earlier else "checked_in",
        "person_id": summary["person_id"],
        "number": summary["number"],
        "name": summary["name"],
        "day": local_day,
        "first_seen": summary["first_seen"],
        "last_seen": summary["last_seen"],
        "visits": summary["visits"],
        "duration": summary["duration"],
        "visitor": visitor,
        "home_branch": summary["home_branch"],
    }


def mark_from_result(result):
    """Mark attendance from a /compare-galleries result when it qualifies."""
    if (
        result.get("status") != "recognized"
        or result.get("source") != "registered"
        or not result.get("registered_id")
    ):
        return {"status": "not_applicable"}

    if result["similarity"] < ATTENDANCE_MIN_SIMILARITY:
        return {
            "status": "low_confidence",
            "min_similarity": ATTENDANCE_MIN_SIMILARITY,
        }

    try:
        return log_sighting(result["registered_id"], similarity=result["similarity"])
    except KeyError:
        return {"status": "not_applicable"}


def list_attendance(day=None):
    """Return who was present on a day and which registered people were not."""
    day = _clean_day(day)
    start, end = settings.local_day_bounds(day)

    with get_connection() as connection:
        rows = _aggregate(connection, start, end)
        details = _details(connection, [r["person_id"] for r in rows])
        places = _places(connection, start, end)

        # Only people who were already registered on that day can be absent.
        registered_rows = connection.execute(
            """
            SELECT id, name, person_number, COALESCE(address, '') AS address
            FROM identities
            WHERE deleted = 0 AND created_at < ?
            ORDER BY name
            """,
            (end,),
        ).fetchall()

    present = [
        {**_row_to_dict(row, details.get(row["person_id"])), "places": places.get(row["person_id"], [])}
        for row in rows
    ]
    present_ids = {row["person_id"] for row in rows}
    absent = [
        {
            "person_id": row["id"],
            "number": row["person_number"],
            "name": row["name"],
            "address": row["address"],
        }
        for row in registered_rows
        if row["id"] not in present_ids
    ]

    return {
        "day": day,
        "present": present,
        "absent": absent,
        "registered_count": len(registered_rows),
    }


def _safe_cell(value):
    """Stop spreadsheet programs from running a name as a formula."""
    text = str(value)
    if text[:1] in ("=", "+", "-", "@"):
        return "'" + text
    return text


def export_attendance_csv(start=None, end=None):
    """Return attendance rows between two dates (inclusive) as CSV text."""
    start = _clean_day(start) if start else None
    end = _clean_day(end) if end else None

    if start and end and start > end:
        raise ValueError("Start date must not be after the end date.")

    out = []

    with get_connection() as connection:
        bounds = connection.execute(
            "SELECT MIN(seen_at) AS lo, MAX(seen_at) AS hi FROM sightings"
        ).fetchone()

        if bounds["lo"]:
            first_day = max(date.fromisoformat(settings.to_local_iso(bounds["lo"])[:10]),
                            date.fromisoformat(start) if start else date.min)
            last_day = min(date.fromisoformat(settings.to_local_iso(bounds["hi"])[:10]),
                           date.fromisoformat(end) if end else date.max)

            day = first_day
            count = 0
            while day <= last_day and count < 3700:
                lo, hi = settings.local_day_bounds(day)
                rows = _aggregate(connection, lo, hi)
                details = _details(connection, [r["person_id"] for r in rows])
                places = _places(connection, lo, hi)
                out.extend(
                    (
                        day.isoformat(),
                        {**_row_to_dict(r, details.get(r["person_id"])), "places": places.get(r["person_id"], [])},
                    )
                    for r in rows
                )
                day += timedelta(days=1)
                count += 1

    out.sort(key=lambda item: (item[0], item[1]["name"]))

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "date",
            "registry_id",
            "name",
            "address",
            "first_seen",
            "last_seen",
            "hours_worked",
            "duration",
            "visits",
            "home_branch",
            "visitor",
            "seen_at_branch",
        ]
    )
    for day_text, row in out:
        writer.writerow(
            [
                day_text,
                row["number"] if row["number"] is not None else "",
                _safe_cell(row["name"]),
                _safe_cell(row["address"]),
                row["first_seen"][11:19],
                row["last_seen"][11:19],
                f"{row['seconds'] / 3600:.2f}",
                row["duration"],
                row["visits"],
                _safe_cell(row["home_branch"]),
                "yes" if row["visitor"] else "",
                _safe_cell(_place_text(row["places"])),
            ]
        )

    # The BOM makes Excel read names with accents correctly.
    return "﻿" + buffer.getvalue()
