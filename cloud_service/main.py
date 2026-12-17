"""FacialIQ cloud service.

Every computer (device) syncs with this service when it has internet. The
service merges the data of all devices of a site and hands it back to them.

  * attendance sightings: appended, never edited; duplicates ignored by id
  * people: newest change wins; deletes travel as tombstones
  * every call is idempotent, so a retry after a dropped connection is safe

Run:  uvicorn main:app --host 0.0.0.0 --port 8080
Settings (environment):  DATABASE_URL, ADMIN_TOKEN, POOL_MAX
Put it behind HTTPS (a reverse proxy such as Caddy or nginx).
"""

import base64
import hashlib
import hmac
import logging
import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

import numpy as np
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

logger = logging.getLogger("facialiq.cloud")

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/facialiq")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
POOL_MAX = int(os.environ.get("POOL_MAX", "10"))
BRANCH_CAPACITY = max(1, int(os.environ.get("BRANCH_CAPACITY", "2000")))   # registered people per home branch
MATCH_MARGIN = 0.05

VISIT_GAP_SECONDS = 300
DUPLICATE_SIMILARITY = 0.60      # same face under two ids
CONFLICT_SIMILARITY = 0.50       # same id but clearly a different face

LOCK_IDENTITIES = 7001
LOCK_SIGHTINGS = 7002

pool: ConnectionPool | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute((Path(__file__).parent / "schema.sql").read_text(encoding="utf-8"))
    pool = ConnectionPool(
        DATABASE_URL,
        min_size=1,
        max_size=POOL_MAX,
        kwargs={"row_factory": dict_row},
        configure=register_vector,
        open=False,
    )
    pool.open(wait=True)
    yield
    pool.close()


app = FastAPI(title="FacialIQ Cloud", version="1.0.0", lifespan=lifespan)


# ---- helpers -------------------------------------------------------------

def _duration(seconds):
    """3725 -> '1h 02m'; under an hour -> '12m'."""
    minutes = int(seconds) // 60
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def _now():
    return datetime.now(timezone.utc)


def _event(conn, site_id, device_id, kind, detail):
    """One line of the activity log shown on the dashboard (the last 5000 are kept)."""
    conn.execute("INSERT INTO events (site_id, device_id, kind, detail) VALUES (%s, %s, %s, %s)",
                 (site_id, device_id, kind, detail[:300]))
    conn.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - 5000")


def _decode_embedding(text):
    try:
        vector = np.frombuffer(base64.b64decode(text, validate=True), dtype="<f4")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("embedding is not valid base64") from exc
    norm = np.linalg.norm(vector)
    if vector.shape != (512,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("embedding must be 512 finite numbers")
    return (vector / norm).astype(np.float32)


def _to_numpy(value):
    """pgvector may hand back its own Vector type; make it a NumPy array."""
    return value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)


def _encode_embedding(vector):
    return base64.b64encode(_to_numpy(vector).astype("<f4").tobytes()).decode("ascii")


def _hash_key(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class Device:
    def __init__(self, row):
        self.id = row["id"]
        self.site_id = row["site_id"]


def current_device(x_device_key: str = Header(default="")):
    if not x_device_key:
        raise HTTPException(status_code=401, detail="Missing device key.")
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT id, site_id FROM devices WHERE key_hash = %s AND NOT revoked",
            (_hash_key(x_device_key),),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Unknown or revoked device key.")
    return Device(row)


def require_admin(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="Admin API is disabled: set ADMIN_TOKEN.")
    if not hmac.compare_digest(x_admin_token.encode(), ADMIN_TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Wrong admin token.")


# ---- system --------------------------------------------------------------

@app.get("/healthz")
def healthz():
    with pool.connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/v1/ping")
def ping(device: Device = Depends(current_device)):
    with pool.connection() as conn:
        conn.execute("UPDATE devices SET last_seen_at = now() WHERE id = %s", (device.id,))
        site = conn.execute("SELECT id, name, timezone FROM sites WHERE id = %s", (device.site_id,)).fetchone()
        cid = conn.execute("SELECT value FROM cloud_info WHERE key = 'cloud_id'").fetchone()["value"]
    return {"ok": True, "server_time": _now().isoformat(), "device_id": device.id, "site": site, "cloud_id": cid}


class DeviceInfoIn(BaseModel):
    branch: str = Field(default="", max_length=200)
    address: str = Field(default="", max_length=300)


@app.post("/v1/device/info")
def device_info(body: DeviceInfoIn, device: Device = Depends(current_device)):
    """A computer tells the cloud which branch it is in and its address."""
    with pool.connection() as conn:
        conn.execute(
            "UPDATE devices SET branch = %s, address = %s WHERE id = %s",
            (body.branch.strip(), body.address.strip(), device.id),
        )
    return {"ok": True}


@app.get("/v1/stats")
def stats(device: Device = Depends(current_device)):
    """How much this site holds in the cloud (for the app's Overview page)."""
    with pool.connection() as conn:
        people = conn.execute(
            "SELECT COUNT(*) FILTER (WHERE NOT deleted) AS people, "
            "COUNT(*) FILTER (WHERE deleted) AS removed "
            "FROM identities WHERE site_id = %s",
            (device.site_id,),
        ).fetchone()
        seen = conn.execute(
            "SELECT COUNT(*) AS n, MAX(seen_at) AS last_seen FROM sightings WHERE site_id = %s",
            (device.site_id,),
        ).fetchone()
        computers = conn.execute(
            "SELECT id, name, COALESCE(branch, '') AS branch, COALESCE(address, '') AS address, last_seen_at "
            "FROM devices WHERE site_id = %s AND NOT revoked ORDER BY name",
            (device.site_id,),
        ).fetchall()
        zone = conn.execute("SELECT timezone FROM sites WHERE id = %s", (device.site_id,)).fetchone()
        tz = ZoneInfo(zone["timezone"])
        today = datetime.now(tz).date()
        day_start = datetime.combine(today, datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
        day_end = datetime.combine(today + timedelta(days=1), datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
        # People, each counted once (not how many times the camera saw them).
        branch_rows = conn.execute(
            "SELECT MIN(home_branch) AS name, COUNT(*) AS n FROM identities "
            "WHERE site_id = %s AND NOT deleted AND COALESCE(home_branch, '') <> '' "
            "GROUP BY lower(home_branch) ORDER BY lower(home_branch)",
            (device.site_id,),
        ).fetchall()
        seen_people = conn.execute(
            "SELECT COUNT(DISTINCT person_id) AS total, "
            "COUNT(DISTINCT person_id) FILTER (WHERE seen_at >= %s AND seen_at < %s) AS today "
            "FROM sightings WHERE site_id = %s",
            (day_start, day_end, device.site_id),
        ).fetchone()
    return {
        "site_id": device.site_id,
        "branch_capacity": BRANCH_CAPACITY,
        "branches": [{"name": b["name"], "people": b["n"], "capacity": BRANCH_CAPACITY} for b in branch_rows],
        "people": int(people["people"]),
        "removed": int(people["removed"]),
        "sightings": int(seen["n"]),
        "people_seen_total": int(seen_people["total"]),
        "people_seen_today": int(seen_people["today"]),
        "last_sighting": seen["last_seen"].isoformat() if seen["last_seen"] else None,
        "devices": len(computers),
        "computers": [
            {
                "id": c["id"],
                "name": c["name"],
                "branch": c["branch"],
                "address": c["address"],
                "this_one": c["id"] == device.id,
                "last_seen": c["last_seen_at"].isoformat() if c["last_seen_at"] else None,
                "online": bool(c["last_seen_at"]) and (_now() - c["last_seen_at"]).total_seconds() < 120,
            }
            for c in computers
        ],
        "server_time": _now().isoformat(),
    }


# ---- admin: create sites and device keys ---------------------------------

class SiteIn(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    name: str = Field(min_length=1, max_length=200)
    timezone: str = "UTC"


class DeviceIn(BaseModel):
    site_id: str
    name: str = Field(min_length=1, max_length=200)


@app.post("/v1/admin/sites", dependencies=[Depends(require_admin)])
def create_site(body: SiteIn):
    try:
        ZoneInfo(body.timezone)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unknown time zone: {body.timezone}") from exc
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO sites (id, name, timezone) VALUES (%s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, timezone = EXCLUDED.timezone",
            (body.id, body.name, body.timezone),
        )
    return {"site_id": body.id}


@app.post("/v1/admin/devices", dependencies=[Depends(require_admin)])
def create_device(body: DeviceIn):
    """Create a computer and return its secret key. The key is shown only once."""
    device_id = secrets.token_hex(8)
    key = secrets.token_urlsafe(32)
    with pool.connection() as conn:
        if conn.execute("SELECT 1 FROM sites WHERE id = %s", (body.site_id,)).fetchone() is None:
            raise HTTPException(status_code=404, detail="Unknown site.")
        conn.execute(
            "INSERT INTO devices (id, site_id, name, key_hash) VALUES (%s, %s, %s, %s)",
            (device_id, body.site_id, body.name, _hash_key(key)),
        )
    return {"device_id": device_id, "site_id": body.site_id, "device_key": key}


@app.post("/v1/admin/devices/{device_id}/revoke", dependencies=[Depends(require_admin)])
def revoke_device(device_id: str):
    with pool.connection() as conn:
        done = conn.execute("UPDATE devices SET revoked = true WHERE id = %s", (device_id,)).rowcount
    if not done:
        raise HTTPException(status_code=404, detail="Unknown device.")
    return {"revoked": device_id}


@app.get("/v1/admin/duplicates", dependencies=[Depends(require_admin)])
def list_duplicates(site_id: str | None = None):
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.site_id, d.identity_a, a.name AS name_a, d.identity_b, b.name AS name_b,
                   d.similarity, d.detected_at, d.status
            FROM duplicate_candidates d
            LEFT JOIN identities a ON a.id = d.identity_a
            LEFT JOIN identities b ON b.id = d.identity_b
            WHERE d.status = 'open' AND (%s::text IS NULL OR d.site_id = %s)
            ORDER BY d.similarity DESC LIMIT 500
            """,
            (site_id, site_id),
        ).fetchall()
    return {"duplicates": rows}


# ---- people --------------------------------------------------------------

class IdentityIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)
    embedding: str | None = None
    updated_at: datetime
    created_at: datetime
    deleted: bool = False
    # Left out by computers on an older version: the stored value is then kept.
    address: str | None = Field(default=None, max_length=300)
    remarks: str | None = Field(default=None, max_length=300)
    person_number: int | None = Field(default=None, ge=1, le=2_000_000_000)
    # base64 of 1 to 5 float32 vectors of 512 numbers; omitted by older computers
    extra_embeddings: str | None = Field(default=None, max_length=20_000)
    home_branch: str | None = Field(default=None, max_length=200)


class IdentityBatch(BaseModel):
    identities: list[IdentityIn] = Field(max_length=500)


MAX_PHOTO_VECTORS = 5


def _decode_extras(text):
    """base64 -> bytes of 1..5 finite 512-vectors, or None if empty."""
    if not text:
        return None
    try:
        raw = base64.b64decode(text, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("extra_embeddings is not valid base64") from exc
    many = np.frombuffer(raw, dtype="<f4")
    if many.size == 0 or many.size % 512 != 0 or many.size // 512 > MAX_PHOTO_VECTORS or not np.all(np.isfinite(many)):
        raise ValueError("extra_embeddings must be 1 to 5 vectors of 512 finite numbers")
    return raw


def _pick_number(conn, site_id, wanted, person_id):
    """The number a person gets: the one asked for if free in this site, else the next free."""
    if wanted is not None:
        clash = conn.execute(
            "SELECT 1 FROM identities WHERE site_id = %s AND person_number = %s AND id <> %s",
            (site_id, wanted, person_id),
        ).fetchone()
        if not clash:
            return wanted
    row = conn.execute(
        "SELECT COALESCE(MAX(person_number), 0) + 1 AS n FROM identities WHERE site_id = %s",
        (site_id,),
    ).fetchone()
    return row["n"]


@app.post("/v1/identities/batch")
def push_identities(body: IdentityBatch, device: Device = Depends(current_device)):
    accepted, conflicts, rejected, full = [], [], [], []
    sent_numbers = {}
    now = _now()

    with pool.connection() as conn:
        with conn.transaction():
            # One writer at a time keeps change_seq in commit order, so a
            # computer pulling "everything after X" can never miss a row.
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_IDENTITIES,))

            for item in body.identities:
                sent_numbers[item.id] = item.person_number
                try:
                    vector = None if item.deleted else _decode_embedding(item.embedding or "")
                    extras = None if item.deleted else _decode_extras(item.extra_embeddings)
                except ValueError:
                    rejected.append(item.id)
                    continue

                # A computer with a wrong clock must not win every conflict.
                updated = min(item.updated_at, now + timedelta(seconds=60))

                branch = " ".join((item.home_branch or "").split()) or None
                existing = conn.execute(
                    "SELECT site_id, updated_at, deleted, origin_device, embedding, address, remarks, person_number, extra_embeddings, home_branch "
                    "FROM identities WHERE id = %s FOR UPDATE",
                    (item.id,),
                ).fetchone()

                if existing is None:
                    if branch and not item.deleted:
                        held = conn.execute(
                            "SELECT COUNT(*) AS n FROM identities WHERE site_id = %s AND NOT deleted "
                            "AND lower(home_branch) = lower(%s)",
                            (device.site_id, branch),
                        ).fetchone()["n"]
                        if held >= BRANCH_CAPACITY:
                            full.append(item.id)  # this branch already holds its maximum
                            _event(conn, device.site_id, device.id, "branch_full",
                                   f"{item.name} refused: {branch} is full")
                            continue
                    _event(conn, device.site_id, device.id, "person_removed" if item.deleted else "person_added",
                           f"{item.name}" + (f" ({branch})" if branch else ""))
                    conn.execute(
                        """
                        INSERT INTO identities
                            (id, site_id, name, embedding, updated_at, created_at, deleted, origin_device,
                             address, remarks, person_number, extra_embeddings, home_branch)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (item.id, device.site_id, item.name, vector, updated, item.created_at,
                         item.deleted, device.id, item.address or "", item.remarks or "",
                         _pick_number(conn, device.site_id, item.person_number, item.id), extras, branch),
                    )
                else:
                    if existing["site_id"] != device.site_id:
                        conflicts.append(item.id)
                        continue

                    if updated < existing["updated_at"]:
                        accepted.append(item.id)  # stale; the device gets the newer one on pull
                        continue

                    if (
                        vector is not None
                        and existing["embedding"] is not None
                        and not existing["deleted"]
                        and existing["origin_device"] != device.id
                        and float(np.dot(vector, _to_numpy(existing["embedding"]))) < CONFLICT_SIMILARITY
                    ):
                        conn.execute(
                            "INSERT INTO identity_conflicts (identity_id, device_id, detail) VALUES (%s, %s, %s)",
                            (item.id, device.id, "Same id, clearly different face."),
                        )
                        _event(conn, device.site_id, device.id, "conflict", f"{item.name}: same id, different face")
                        conflicts.append(item.id)
                        continue

                    conn.execute(
                        """
                        UPDATE identities
                        SET name = %s, embedding = %s, updated_at = %s, deleted = %s,
                            origin_device = %s, address = %s, remarks = %s, person_number = %s,
                            extra_embeddings = %s, home_branch = %s,
                            change_seq = nextval('identity_change_seq')
                        WHERE id = %s
                        """,
                        (
                            item.name, vector, updated, item.deleted, device.id,
                            existing["address"] if item.address is None else item.address,
                            existing["remarks"] if item.remarks is None else item.remarks,
                            existing["person_number"]
                            if existing["person_number"] is not None
                            else _pick_number(conn, device.site_id, item.person_number, item.id),
                            None if item.deleted
                            else (existing["extra_embeddings"] if "extra_embeddings" not in item.model_fields_set else extras),
                            existing["home_branch"] if item.home_branch is None else branch,
                            item.id,
                        ),
                    )
                    if item.deleted and not existing["deleted"]:
                        _event(conn, device.site_id, device.id, "person_removed", item.name)

                if vector is not None:
                    # Exact search inside this site only. (The "+ 0" stops
                    # Postgres from using an approximate index, which could
                    # miss a duplicate when other sites share the table.)
                    near = conn.execute(
                        """
                        SELECT id, 1 - (embedding <=> %s) AS similarity
                        FROM identities
                        WHERE site_id = %s AND NOT deleted AND id <> %s AND embedding IS NOT NULL
                        ORDER BY (embedding <=> %s) + 0
                        LIMIT 1
                        """,
                        (vector, device.site_id, item.id, vector),
                    ).fetchone()
                    if near and near["similarity"] >= DUPLICATE_SIMILARITY:
                        a, b = sorted([item.id, near["id"]])
                        conn.execute(
                            "INSERT INTO duplicate_candidates (site_id, identity_a, identity_b, similarity) "
                            "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                            (device.site_id, a, b, float(near["similarity"])),
                        )

                accepted.append(item.id)

            # Tell the computer the final number of each person when it differs
            # from what it sent (two computers can pick the same one offline).
            numbers = {}
            if accepted:
                for r in conn.execute(
                    "SELECT id, person_number FROM identities WHERE id = ANY(%s)", (accepted,)
                ).fetchall():
                    if r["person_number"] is not None and sent_numbers.get(r["id"]) != r["person_number"]:
                        numbers[r["id"]] = r["person_number"]

    return {"accepted": accepted, "conflicts": conflicts, "rejected": rejected, "full": full, "numbers": numbers}


@app.get("/v1/identities/changes")
def identity_changes(
    since: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=1000),
    branch: str = Query("", max_length=200),
    device: Device = Depends(current_device),
):
    branch = " ".join(branch.split())
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT id, name, embedding, updated_at, created_at, deleted, origin_device, change_seq,
                   address, remarks, person_number, extra_embeddings, home_branch
            FROM identities
            WHERE site_id = %s AND change_seq > %s
              AND (%s = '' OR COALESCE(home_branch, '') = '' OR lower(home_branch) = lower(%s))
            ORDER BY change_seq
            LIMIT %s
            """,
            (device.site_id, since, branch, branch, limit),
        ).fetchall()

    items = [
        {
            "id": r["id"],
            "name": r["name"],
            "embedding": None if r["embedding"] is None else _encode_embedding(r["embedding"]),
            "updated_at": r["updated_at"].isoformat(),
            "created_at": r["created_at"].isoformat(),
            "deleted": r["deleted"],
            "address": r["address"] or "",
            "remarks": r["remarks"] or "",
            "person_number": r["person_number"],
            "home_branch": r["home_branch"] or "",
            "extra_embeddings": None
            if r["extra_embeddings"] is None
            else base64.b64encode(bytes(r["extra_embeddings"])).decode("ascii"),
        }
        for r in rows
        if r["origin_device"] != device.id  # the device already has its own changes
    ]
    return {
        "items": items,
        "next": rows[-1]["change_seq"] if rows else since,
        "more": len(rows) == limit,
    }


# ---- who is this face? (used by a branch that does not know the person) ----

class IdentifyIn(BaseModel):
    embedding: str
    min_similarity: float = Field(default=0.45, ge=0.2, le=1.0)


@app.post("/v1/identify")
def identify(body: IdentifyIn, device: Device = Depends(current_device)):
    """Search every branch of the site for a face. Returns the person or no match."""
    try:
        vector = _decode_embedding(body.embedding)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with pool.connection() as conn:
        near = conn.execute(
            """
            SELECT id, name, embedding, address, remarks, person_number, extra_embeddings, home_branch,
                   1 - (embedding <=> %s) AS similarity
            FROM identities
            WHERE site_id = %s AND NOT deleted AND embedding IS NOT NULL
            ORDER BY (embedding <=> %s) + 0
            LIMIT 2
            """,
            (vector, device.site_id, vector),
        ).fetchall()
    reason, r, best = None, None, 0.0
    if near and float(near[0]["similarity"]) >= body.min_similarity:
        best = float(near[0]["similarity"])
        if len(near) > 1 and float(near[1]["similarity"]) >= body.min_similarity and best - float(near[1]["similarity"]) < MATCH_MARGIN:
            reason = "ambiguous"
        else:
            r = near[0]
    with pool.connection() as conn:
        where = conn.execute("SELECT name, COALESCE(branch, '') AS branch FROM devices WHERE id = %s", (device.id,)).fetchone()
        at = where["name"] + (f" ({where['branch']})" if where["branch"] else "")
        if r:
            _event(conn, device.site_id, device.id, "lookup", f"{r['name']} (home {r['home_branch'] or '-'}) recognised at {at}")
        else:
            _event(conn, device.site_id, device.id, "lookup_miss", f"unknown face at {at}" + (f" ({reason})" if reason else ""))
    if r is None:
        return {"match": None, **({"reason": reason} if reason else {})}
    return {"match": {
        "id": r["id"], "name": r["name"], "similarity": best,
        "embedding": _encode_embedding(r["embedding"]),
        "extra_embeddings": None if r["extra_embeddings"] is None
        else base64.b64encode(bytes(r["extra_embeddings"])).decode("ascii"),
        "address": r["address"] or "", "remarks": r["remarks"] or "",
        "person_number": r["person_number"], "home_branch": r["home_branch"] or ""}}


# ---- sightings -----------------------------------------------------------

class SightingIn(BaseModel):
    id: UUID
    person_id: str = Field(min_length=1, max_length=200)
    seen_at: datetime
    similarity: float | None = None


class SightingBatch(BaseModel):
    sightings: list[SightingIn] = Field(max_length=2000)


@app.post("/v1/sightings/batch")
def push_sightings(body: SightingBatch, device: Device = Depends(current_device)):
    now = _now()
    ok, rejected = [], []
    for item in body.sightings:
        # Refuse impossible times (a wrong clock) instead of polluting reports.
        if item.seen_at > now + timedelta(days=1) or item.seen_at < now - timedelta(days=800):
            rejected.append(str(item.id))
        else:
            ok.append(item)

    with pool.connection() as conn:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_SIGHTINGS,))
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO sightings (id, site_id, device_id, person_id, seen_at, similarity)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    [(s.id, device.site_id, device.id, s.person_id, s.seen_at, s.similarity) for s in ok],
                )
            if ok:
                _event(conn, device.site_id, device.id, "sightings", f"{len(ok)} attendance record(s) received")

    return {"accepted": [str(s.id) for s in ok], "rejected": rejected}


@app.get("/v1/sightings/changes")
def sighting_changes(
    since: int = Query(0, ge=0),
    limit: int = Query(2000, ge=1, le=5000),
    min_seen_at: datetime | None = None,
    branch: str = Query("", max_length=200),
    device: Device = Depends(current_device),
):
    branch = " ".join(branch.split())
    with pool.connection() as conn:
        # With a branch: sightings of this branch's people (anywhere) or made at this branch's computers.
        rows = conn.execute(
            """
            SELECT s.id, s.seq, s.person_id, s.device_id, s.seen_at, s.similarity,
                   COALESCE(d.branch, '') AS dbranch, COALESCE(d.address, '') AS daddress,
                   COALESCE(d.name, '') AS dname
            FROM sightings s
            LEFT JOIN identities i ON i.id = s.person_id
            LEFT JOIN devices d ON d.id = s.device_id
            WHERE s.site_id = %s AND s.seq > %s AND s.device_id <> %s
              AND (%s::timestamptz IS NULL OR s.seen_at >= %s)
              AND (%s = '' OR COALESCE(i.home_branch, '') = '' OR lower(i.home_branch) = lower(%s)
                   OR lower(COALESCE(d.branch, '')) = lower(%s))
            ORDER BY s.seq
            LIMIT %s
            """,
            (device.site_id, since, device.id, min_seen_at, min_seen_at, branch, branch, branch, limit),
        ).fetchall()

    return {
        "items": [
            {
                "id": str(r["id"]),
                "person_id": r["person_id"],
                "device_id": r["device_id"],
                "seen_at": r["seen_at"].isoformat(),
                "similarity": r["similarity"],
                # where it happened, so the person's home branch can show it
                "branch": r["dbranch"],
                "address": r["daddress"],
                "computer": r["dname"],
            }
            for r in rows
        ],
        "next": rows[-1]["seq"] if rows else since,
        "more": len(rows) == limit,
    }


# ---- merged attendance report --------------------------------------------

@app.get("/v1/attendance")
def attendance(day: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"), device: Device = Depends(current_device)):
    """Attendance of the whole site for one day, merged from all computers."""
    return build_attendance(device.site_id, day)


def build_attendance(site_id, day):
    with pool.connection() as conn:
        site = conn.execute("SELECT timezone FROM sites WHERE id = %s", (site_id,)).fetchone()
        tz = ZoneInfo(site["timezone"])
        try:
            d = datetime.fromisoformat(day).date()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Bad date.") from exc
        start = datetime.combine(d, datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
        end = datetime.combine(d + timedelta(days=1), datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)

        rows = conn.execute(
            """
            WITH s AS (
                SELECT person_id, seen_at, device_id,
                       EXTRACT(EPOCH FROM seen_at - LAG(seen_at) OVER (PARTITION BY person_id ORDER BY seen_at)) AS gap
                FROM sightings
                WHERE site_id = %s AND seen_at >= %s AND seen_at < %s
            )
            SELECT s.person_id, i.name, i.person_number, COALESCE(i.address, '') AS address,
                   COALESCE(i.home_branch, '') AS home_branch,
                   MIN(s.seen_at) AS first_seen, MAX(s.seen_at) AS last_seen,
                   1 + COUNT(*) FILTER (WHERE gap >= %s) AS visits,
                   COUNT(DISTINCT s.device_id) AS devices
            FROM s LEFT JOIN identities i ON i.id = s.person_id
            GROUP BY s.person_id, i.name, i.person_number, i.address, i.home_branch
            ORDER BY MIN(s.seen_at), s.person_id
            """,
            (site_id, start, end, VISIT_GAP_SECONDS),
        ).fetchall()

        # Which computer / branch saw each person that day.
        place_rows = conn.execute(
            """
            SELECT DISTINCT s.person_id, d.name AS computer,
                   COALESCE(d.branch, '') AS branch, COALESCE(d.address, '') AS address
            FROM sightings s JOIN devices d ON d.id = s.device_id
            WHERE s.site_id = %s AND s.seen_at >= %s AND s.seen_at < %s
            ORDER BY d.name
            """,
            (site_id, start, end),
        ).fetchall()
        places = {}
        for pr in place_rows:
            places.setdefault(pr["person_id"], []).append(
                {"computer": pr["computer"], "branch": pr["branch"], "address": pr["address"]}
            )

        # Everyone registered by that day (from any computer) who was not seen.
        registered = conn.execute(
            """
            SELECT id, name, person_number, COALESCE(address, '') AS address
            FROM identities
            WHERE site_id = %s AND NOT deleted AND created_at < %s
            ORDER BY name
            """,
            (site_id, end),
        ).fetchall()

    present = []
    for r in rows:
        seconds = int((r["last_seen"] - r["first_seen"]).total_seconds())
        present.append(
            {
                "person_id": r["person_id"],
                "number": r["person_number"],
                "name": r["name"] or r["person_id"],
                "address": r["address"],
                "duration": _duration(seconds),
                "places": places.get(r["person_id"], []),
                "home_branch": r["home_branch"],
                "visitor": bool(r["home_branch"] and any(
                    z["branch"] and z["branch"].lower() != r["home_branch"].lower()
                    for z in places.get(r["person_id"], []))),
                "first_seen": r["first_seen"].astimezone(tz).strftime("%Y-%m-%dT%H:%M:%S"),
                "last_seen": r["last_seen"].astimezone(tz).strftime("%Y-%m-%dT%H:%M:%S"),
                "visits": int(r["visits"]),
                "devices": int(r["devices"]),
                "seconds": seconds,
                "hours": round(seconds / 3600, 2),
            }
        )
    present_ids = {r["person_id"] for r in rows}
    absent = [
        {"person_id": r["id"], "number": r["person_number"], "name": r["name"], "address": r["address"]}
        for r in registered
        if r["id"] not in present_ids
    ]
    return {
        "day": day,
        "site_id": site_id,
        "present": present,
        "absent": absent,
        "registered_count": len(registered),
    }


# ---- dashboard (read-only, protected by the admin token; no face data) ----

from fastapi.responses import HTMLResponse


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard_page():
    return HTMLResponse((Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store"})


@app.get("/v1/admin/overview", dependencies=[Depends(require_admin)])
def admin_overview(site_id: str | None = None):
    now = _now()
    out = []
    with pool.connection() as conn:
        ids = [site_id] if site_id else [r["id"] for r in conn.execute("SELECT id FROM sites ORDER BY id").fetchall()]
        for sid in ids:
            site = conn.execute("SELECT id, name, timezone FROM sites WHERE id = %s", (sid,)).fetchone()
            if site is None:
                continue
            tz = ZoneInfo(site["timezone"])
            today = datetime.now(tz).date()
            start = datetime.combine(today, datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
            end = datetime.combine(today + timedelta(days=1), datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
            n = conn.execute("SELECT COUNT(*) FILTER (WHERE NOT deleted) AS people, COUNT(*) FILTER (WHERE deleted) AS removed "
                             "FROM identities WHERE site_id = %s", (sid,)).fetchone()
            sg = conn.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT person_id) FILTER (WHERE seen_at >= %s AND seen_at < %s) AS today "
                              "FROM sightings WHERE site_id = %s", (start, end, sid)).fetchone()
            branches = conn.execute(
                "SELECT MIN(home_branch) AS name, COUNT(*) AS n FROM identities WHERE site_id = %s AND NOT deleted "
                "AND COALESCE(home_branch, '') <> '' GROUP BY lower(home_branch) ORDER BY lower(home_branch)", (sid,)).fetchall()
            unassigned = conn.execute("SELECT COUNT(*) AS n FROM identities WHERE site_id = %s AND NOT deleted "
                                      "AND COALESCE(home_branch, '') = ''", (sid,)).fetchone()["n"]
            comps = conn.execute("SELECT id, name, COALESCE(branch, '') AS branch, COALESCE(address, '') AS address, last_seen_at, revoked "
                                 "FROM devices WHERE site_id = %s ORDER BY name", (sid,)).fetchall()
            dups = conn.execute("SELECT COUNT(*) AS n FROM duplicate_candidates WHERE site_id = %s AND status = 'open'", (sid,)).fetchone()["n"]
            confl = conn.execute("SELECT COUNT(*) AS n FROM identity_conflicts WHERE identity_id IN "
                                 "(SELECT id FROM identities WHERE site_id = %s)", (sid,)).fetchone()["n"]
            out.append({
                "id": site["id"], "name": site["name"], "timezone": site["timezone"],
                "people": int(n["people"]), "removed": int(n["removed"]), "unassigned": unassigned,
                "sightings": sg["n"], "people_seen_today": sg["today"],
                "branches": [{"name": b["name"], "people": b["n"], "capacity": BRANCH_CAPACITY} for b in branches],
                "computers": [{"name": c["name"], "branch": c["branch"], "address": c["address"], "revoked": bool(c["revoked"]),
                               "last_seen": c["last_seen_at"].isoformat() if c["last_seen_at"] else None,
                               "online": bool(c["last_seen_at"]) and not c["revoked"] and (now - c["last_seen_at"]).total_seconds() < 120}
                              for c in comps],
                "open_duplicates": dups, "conflicts": confl})
    return {"edition": "docker", "server_time": now.isoformat(), "branch_capacity": BRANCH_CAPACITY, "sites": out}


@app.get("/v1/admin/people", dependencies=[Depends(require_admin)])
def admin_people(site_id: str, q: str = "", branch: str = "", removed: bool = False,
                 limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    q = q.strip()
    branch = branch.strip()
    like = f"%{q.lower()}%"
    base = ("FROM identities WHERE site_id = %s AND deleted = %s AND (%s = '' OR lower(name) LIKE %s OR person_number::text = %s) "
            "AND (%s = '' OR lower(COALESCE(home_branch, '')) = lower(%s))")
    args = (site_id, removed, q, like, q, branch, branch)
    with pool.connection() as conn:
        total = conn.execute("SELECT COUNT(*) AS n " + base, args).fetchone()["n"]
        rows = conn.execute("SELECT id, name, person_number, COALESCE(home_branch, '') AS home_branch, COALESCE(address, '') AS address, "
                            "created_at, updated_at " + base + " ORDER BY person_number, id LIMIT %s OFFSET %s",
                            args + (limit, offset)).fetchall()
    return {"total": total, "people": [
        {"id": r["id"], "number": r["person_number"], "name": r["name"], "home_branch": r["home_branch"],
         "address": r["address"], "registered": r["created_at"].isoformat(), "changed": r["updated_at"].isoformat()} for r in rows]}


@app.get("/v1/admin/attendance", dependencies=[Depends(require_admin)])
def admin_attendance(site_id: str, day: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$")):
    return build_attendance(site_id, day)


@app.get("/v1/admin/activity", dependencies=[Depends(require_admin)])
def admin_activity(site_id: str | None = None, limit: int = Query(100, ge=1, le=500)):
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT e.id, e.ts, e.kind, e.detail, COALESCE(d.name, '') AS computer FROM events e "
            "LEFT JOIN devices d ON d.id = e.device_id WHERE (%s::text IS NULL OR e.site_id = %s) "
            "ORDER BY e.id DESC LIMIT %s", (site_id, site_id, limit)).fetchall()
    return {"events": [{"id": r["id"], "time": r["ts"].isoformat(), "kind": r["kind"], "detail": r["detail"],
                        "computer": r["computer"]} for r in rows]}
