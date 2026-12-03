"""FacialIQ cloud service - LITE edition (no Docker, no database server).

Same API as the Docker/PostgreSQL cloud, but the data lives in one SQLite file
(cloud_data/cloud.db). It runs from a normal terminal inside your project's
Python environment:

    python -m uvicorn main:app --host 0.0.0.0 --port 8080

Settings (environment or a cloud.env file next to this file):
    ADMIN_TOKEN   password for the admin API (required to create sites/devices)
    CLOUD_DB      path of the database file (default cloud_data/cloud.db)

Good for: one or a few branches, up to some tens of thousands of people.
For very large installations use the PostgreSQL edition.
"""

import base64
import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

HERE = Path(__file__).parent


def _load_env_file():
    f = HERE / "cloud.env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file()

logger = logging.getLogger("facialiq.cloud")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
DB_PATH = Path(os.environ.get("CLOUD_DB", str(HERE / "cloud_data" / "cloud.db")))

VISIT_GAP_SECONDS = 300
DUPLICATE_SIMILARITY = 0.60
CONFLICT_SIMILARITY = 0.50
MAX_PHOTO_VECTORS = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS sites (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, timezone TEXT NOT NULL DEFAULT 'UTC', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS devices (
    id TEXT PRIMARY KEY, site_id TEXT NOT NULL REFERENCES sites(id), name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE, revoked INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
    last_seen_at TEXT, branch TEXT, address TEXT);
CREATE TABLE IF NOT EXISTS identities (
    id TEXT PRIMARY KEY, site_id TEXT NOT NULL REFERENCES sites(id), name TEXT NOT NULL,
    embedding BLOB, updated_at TEXT NOT NULL, created_at TEXT NOT NULL, deleted INTEGER NOT NULL DEFAULT 0,
    origin_device TEXT, change_seq INTEGER NOT NULL, address TEXT, remarks TEXT, person_number INTEGER,
    extra_embeddings BLOB);
CREATE INDEX IF NOT EXISTS idx_identities_site_seq ON identities (site_id, change_seq);
CREATE INDEX IF NOT EXISTS idx_identities_site_number ON identities (site_id, person_number);
CREATE TABLE IF NOT EXISTS sightings (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, site_id TEXT NOT NULL,
    device_id TEXT NOT NULL, person_id TEXT NOT NULL, seen_at TEXT NOT NULL, similarity REAL, received_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_sightings_site_seq ON sightings (site_id, seq);
CREATE INDEX IF NOT EXISTS idx_sightings_site_seen ON sightings (site_id, seen_at);
CREATE TABLE IF NOT EXISTS duplicate_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, site_id TEXT NOT NULL, identity_a TEXT NOT NULL, identity_b TEXT NOT NULL,
    similarity REAL NOT NULL, detected_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
    UNIQUE (identity_a, identity_b));
CREATE TABLE IF NOT EXISTS identity_conflicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, identity_id TEXT NOT NULL, device_id TEXT NOT NULL,
    detail TEXT NOT NULL, detected_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS cloud_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


# ---- time helpers: UTC text with a fixed width, so text order == time order ----

def _now():
    return datetime.now(timezone.utc)


def _ts(dt):
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def _dt(text):
    return None if not text else datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)


def _iso(text):
    d = _dt(text)
    return None if d is None else d.isoformat()


# ---- database ----

def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


@contextmanager
def db(write=False):
    conn = _connect()
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")  # one writer at a time -> change_seq stays in commit order
        try:
            yield conn
            if write:
                conn.execute("COMMIT")
        except BaseException:
            if write and conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def _next(conn, name):
    row = conn.execute("SELECT value FROM counters WHERE name = ?", (name,)).fetchone()
    value = (row["value"] if row else 0) + 1
    conn.execute("INSERT INTO counters (name, value) VALUES (?, ?) "
                 "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (name, value))
    return value


def init_db():
    with db(write=True) as conn:
        for stmt in SCHEMA.split(";"):
            if stmt.strip():
                conn.execute(stmt)
        if not conn.execute("SELECT 1 FROM cloud_info WHERE key = 'cloud_id'").fetchone():
            conn.execute("INSERT INTO cloud_info (key, value) VALUES ('cloud_id', ?)", (secrets.token_hex(8),))


def cloud_id():
    with db() as conn:
        return conn.execute("SELECT value FROM cloud_info WHERE key = 'cloud_id'").fetchone()["value"]


app = FastAPI(title="FacialIQ Cloud (lite)", version="1.0.0-lite")


@app.on_event("startup")
def _startup():
    init_db()


# ---- helpers ----

def _duration(seconds):
    minutes = int(seconds) // 60
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def _decode_embedding(text):
    try:
        vector = np.frombuffer(base64.b64decode(text, validate=True), dtype="<f4")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("embedding is not valid base64") from exc
    norm = np.linalg.norm(vector)
    if vector.shape != (512,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("embedding must be 512 finite numbers")
    return (vector / norm).astype(np.float32)


def _decode_extras(text):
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


def _vec(blob):
    return None if blob is None else np.frombuffer(bytes(blob), dtype="<f4")


def _hash_key(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class Device:
    def __init__(self, row):
        self.id = row["id"]
        self.site_id = row["site_id"]


def current_device(x_device_key: str = Header(default="")):
    if not x_device_key:
        raise HTTPException(status_code=401, detail="Missing device key.")
    with db() as conn:
        row = conn.execute("SELECT id, site_id FROM devices WHERE key_hash = ? AND revoked = 0",
                           (_hash_key(x_device_key),)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Unknown or revoked device key.")
    return Device(row)


def require_admin(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="Admin API is disabled: set ADMIN_TOKEN.")
    if not hmac.compare_digest(x_admin_token.encode(), ADMIN_TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Wrong admin token.")


def _day_bounds(tz, d):
    start = datetime.combine(d, datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
    end = datetime.combine(d + timedelta(days=1), datetime.min.time(), tzinfo=tz).astimezone(timezone.utc)
    return start, end


# ---- system ----

@app.get("/healthz")
def healthz():
    with db() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok", "edition": "lite"}


@app.get("/v1/ping")
def ping(device: Device = Depends(current_device)):
    with db(write=True) as conn:
        conn.execute("UPDATE devices SET last_seen_at = ? WHERE id = ?", (_ts(_now()), device.id))
        site = conn.execute("SELECT id, name, timezone FROM sites WHERE id = ?", (device.site_id,)).fetchone()
        cid = conn.execute("SELECT value FROM cloud_info WHERE key = 'cloud_id'").fetchone()["value"]
    return {"ok": True, "server_time": _now().isoformat(), "device_id": device.id,
            "site": dict(site), "cloud_id": cid}


class DeviceInfoIn(BaseModel):
    branch: str = Field(default="", max_length=200)
    address: str = Field(default="", max_length=300)


@app.post("/v1/device/info")
def device_info(body: DeviceInfoIn, device: Device = Depends(current_device)):
    with db(write=True) as conn:
        conn.execute("UPDATE devices SET branch = ?, address = ? WHERE id = ?",
                     (body.branch.strip(), body.address.strip(), device.id))
    return {"ok": True}


@app.get("/v1/stats")
def stats(device: Device = Depends(current_device)):
    with db() as conn:
        people = conn.execute(
            "SELECT COALESCE(SUM(deleted = 0), 0) AS people, COALESCE(SUM(deleted = 1), 0) AS removed "
            "FROM identities WHERE site_id = ?", (device.site_id,)).fetchone()
        seen = conn.execute("SELECT COUNT(*) AS n, MAX(seen_at) AS last_seen FROM sightings WHERE site_id = ?",
                            (device.site_id,)).fetchone()
        computers = conn.execute(
            "SELECT id, name, COALESCE(branch, '') AS branch, COALESCE(address, '') AS address, last_seen_at "
            "FROM devices WHERE site_id = ? AND revoked = 0 ORDER BY name", (device.site_id,)).fetchall()
        zone = conn.execute("SELECT timezone FROM sites WHERE id = ?", (device.site_id,)).fetchone()
        tz = ZoneInfo(zone["timezone"])
        start, end = _day_bounds(tz, datetime.now(tz).date())
        sp = conn.execute(
            "SELECT COUNT(DISTINCT person_id) AS total, "
            "COUNT(DISTINCT CASE WHEN seen_at >= ? AND seen_at < ? THEN person_id END) AS today "
            "FROM sightings WHERE site_id = ?", (_ts(start), _ts(end), device.site_id)).fetchone()
    now = _now()
    return {
        "site_id": device.site_id,
        "people": int(people["people"]),
        "removed": int(people["removed"]),
        "sightings": int(seen["n"]),
        "people_seen_total": int(sp["total"]),
        "people_seen_today": int(sp["today"]),
        "last_sighting": _iso(seen["last_seen"]),
        "devices": len(computers),
        "computers": [
            {"name": c["name"], "branch": c["branch"], "address": c["address"],
             "this_one": c["id"] == device.id, "last_seen": _iso(c["last_seen_at"]),
             "online": bool(c["last_seen_at"]) and (now - _dt(c["last_seen_at"])).total_seconds() < 120}
            for c in computers
        ],
        "server_time": now.isoformat(),
    }


# ---- admin ----

class SiteIn(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    name: str = Field(min_length=1, max_length=200)
    timezone: str = "UTC"


class DeviceIn(BaseModel):
    site_id: str
    name: str = Field(min_length=1, max_length=200)


def make_site(conn, site_id, name, tz):
    conn.execute("INSERT INTO sites (id, name, timezone, created_at) VALUES (?, ?, ?, ?) "
                 "ON CONFLICT(id) DO UPDATE SET name = excluded.name, timezone = excluded.timezone",
                 (site_id, name, tz, _ts(_now())))


def make_device(conn, site_id, name):
    device_id, key = secrets.token_hex(8), secrets.token_urlsafe(32)
    conn.execute("INSERT INTO devices (id, site_id, name, key_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                 (device_id, site_id, name, _hash_key(key), _ts(_now())))
    return device_id, key


@app.post("/v1/admin/sites", dependencies=[Depends(require_admin)])
def create_site(body: SiteIn):
    try:
        ZoneInfo(body.timezone)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unknown time zone: {body.timezone}") from exc
    with db(write=True) as conn:
        make_site(conn, body.id, body.name, body.timezone)
    return {"site_id": body.id}


@app.post("/v1/admin/devices", dependencies=[Depends(require_admin)])
def create_device(body: DeviceIn):
    with db(write=True) as conn:
        if conn.execute("SELECT 1 FROM sites WHERE id = ?", (body.site_id,)).fetchone() is None:
            raise HTTPException(status_code=404, detail="Unknown site.")
        device_id, key = make_device(conn, body.site_id, body.name)
    return {"device_id": device_id, "site_id": body.site_id, "device_key": key}


@app.post("/v1/admin/devices/{device_id}/revoke", dependencies=[Depends(require_admin)])
def revoke_device(device_id: str):
    with db(write=True) as conn:
        done = conn.execute("UPDATE devices SET revoked = 1 WHERE id = ?", (device_id,)).rowcount
    if not done:
        raise HTTPException(status_code=404, detail="Unknown device.")
    return {"revoked": device_id}


@app.get("/v1/admin/duplicates", dependencies=[Depends(require_admin)])
def list_duplicates(site_id: str | None = None):
    with db() as conn:
        rows = conn.execute(
            """SELECT d.id, d.site_id, d.identity_a, a.name AS name_a, d.identity_b, b.name AS name_b,
                      d.similarity, d.detected_at, d.status
               FROM duplicate_candidates d
               LEFT JOIN identities a ON a.id = d.identity_a
               LEFT JOIN identities b ON b.id = d.identity_b
               WHERE d.status = 'open' AND (? IS NULL OR d.site_id = ?)
               ORDER BY d.similarity DESC LIMIT 500""", (site_id, site_id)).fetchall()
    out = []
    for r in rows:
        r = dict(r)
        r["detected_at"] = _iso(r["detected_at"])
        out.append(r)
    return {"duplicates": out}


# ---- people ----

class IdentityIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)
    embedding: str | None = None
    updated_at: datetime
    created_at: datetime
    deleted: bool = False
    address: str | None = Field(default=None, max_length=300)
    remarks: str | None = Field(default=None, max_length=300)
    person_number: int | None = Field(default=None, ge=1, le=2_000_000_000)
    extra_embeddings: str | None = Field(default=None, max_length=20_000)


class IdentityBatch(BaseModel):
    identities: list[IdentityIn] = Field(max_length=500)


def _pick_number(conn, site_id, wanted, person_id):
    if wanted is not None:
        if not conn.execute("SELECT 1 FROM identities WHERE site_id = ? AND person_number = ? AND id <> ?",
                            (site_id, wanted, person_id)).fetchone():
            return wanted
    return conn.execute("SELECT COALESCE(MAX(person_number), 0) + 1 AS n FROM identities WHERE site_id = ?",
                        (site_id,)).fetchone()["n"]


class _Index:
    """All live faces of one site as a matrix, kept current during a batch."""

    def __init__(self, conn, site_id):
        rows = conn.execute("SELECT id, embedding FROM identities WHERE site_id = ? AND deleted = 0 "
                            "AND embedding IS NOT NULL", (site_id,)).fetchall()
        self.ids = [r["id"] for r in rows]
        self.pos = {i: n for n, i in enumerate(self.ids)}
        self.mat = np.stack([_vec(r["embedding"]) for r in rows]) if rows else np.zeros((0, 512), np.float32)

    def set(self, pid, vec):
        if pid in self.pos:
            self.mat[self.pos[pid]] = vec
        else:
            self.pos[pid] = len(self.ids)
            self.ids.append(pid)
            self.mat = np.vstack([self.mat, vec[None, :]])

    def drop(self, pid):
        if pid in self.pos:
            self.mat[self.pos[pid]] = 0.0  # a zero row never matches

    def nearest(self, vec, skip):
        if not len(self.ids):
            return None, 0.0
        sims = self.mat @ vec
        if skip in self.pos:
            sims[self.pos[skip]] = -2.0
        n = int(np.argmax(sims))
        return (self.ids[n], float(sims[n])) if sims[n] > -2.0 else (None, 0.0)


@app.post("/v1/identities/batch")
def push_identities(body: IdentityBatch, device: Device = Depends(current_device)):
    accepted, conflicts, rejected = [], [], []
    sent_numbers = {}
    now = _now()
    site = device.site_id

    with db(write=True) as conn:
        index = None
        for item in body.identities:
            sent_numbers[item.id] = item.person_number
            try:
                vector = None if item.deleted else _decode_embedding(item.embedding or "")
                extras = None if item.deleted else _decode_extras(item.extra_embeddings)
            except ValueError:
                rejected.append(item.id)
                continue

            updated = min(item.updated_at if item.updated_at.tzinfo else item.updated_at.replace(tzinfo=timezone.utc),
                          now + timedelta(seconds=60))
            created = item.created_at
            vblob = None if vector is None else vector.astype("<f4").tobytes()

            existing = conn.execute(
                "SELECT site_id, updated_at, deleted, origin_device, embedding, address, remarks, person_number, "
                "extra_embeddings FROM identities WHERE id = ?", (item.id,)).fetchone()

            if existing is None:
                conn.execute(
                    """INSERT INTO identities (id, site_id, name, embedding, updated_at, created_at, deleted,
                           origin_device, change_seq, address, remarks, person_number, extra_embeddings)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (item.id, site, item.name, vblob, _ts(updated), _ts(created), int(item.deleted), device.id,
                     _next(conn, "identity_change_seq"), item.address or "", item.remarks or "",
                     _pick_number(conn, site, item.person_number, item.id), extras))
            else:
                if existing["site_id"] != site:
                    conflicts.append(item.id)
                    continue
                if _ts(updated) < existing["updated_at"]:
                    accepted.append(item.id)  # stale; the device gets the newer one on pull
                    continue
                if (vector is not None and existing["embedding"] is not None and not existing["deleted"]
                        and existing["origin_device"] != device.id
                        and float(np.dot(vector, _vec(existing["embedding"]))) < CONFLICT_SIMILARITY):
                    conn.execute("INSERT INTO identity_conflicts (identity_id, device_id, detail, detected_at) "
                                 "VALUES (?, ?, ?, ?)", (item.id, device.id, "Same id, clearly different face.",
                                                         _ts(now)))
                    conflicts.append(item.id)
                    continue
                conn.execute(
                    """UPDATE identities SET name = ?, embedding = ?, updated_at = ?, deleted = ?, origin_device = ?,
                           address = ?, remarks = ?, person_number = ?, extra_embeddings = ?, change_seq = ?
                       WHERE id = ?""",
                    (item.name, vblob, _ts(updated), int(item.deleted), device.id,
                     existing["address"] if item.address is None else item.address,
                     existing["remarks"] if item.remarks is None else item.remarks,
                     existing["person_number"] if existing["person_number"] is not None
                     else _pick_number(conn, site, item.person_number, item.id),
                     None if item.deleted
                     else (existing["extra_embeddings"] if "extra_embeddings" not in item.model_fields_set else extras),
                     _next(conn, "identity_change_seq"), item.id))

            if index is None:
                index = _Index(conn, site)
            if vector is not None:
                other, sim = index.nearest(vector, item.id)
                index.set(item.id, vector)
                if other is not None and sim >= DUPLICATE_SIMILARITY:
                    a, b = sorted([item.id, other])
                    conn.execute("INSERT OR IGNORE INTO duplicate_candidates "
                                 "(site_id, identity_a, identity_b, similarity, detected_at) VALUES (?, ?, ?, ?, ?)",
                                 (site, a, b, sim, _ts(now)))
            else:
                index.drop(item.id)
            accepted.append(item.id)

        numbers = {}
        for i in range(0, len(accepted), 500):
            chunk = accepted[i:i + 500]
            q = ",".join("?" * len(chunk))
            for r in conn.execute(f"SELECT id, person_number FROM identities WHERE id IN ({q})", chunk):
                if r["person_number"] is not None and sent_numbers.get(r["id"]) != r["person_number"]:
                    numbers[r["id"]] = r["person_number"]

    return {"accepted": accepted, "conflicts": conflicts, "rejected": rejected, "numbers": numbers}


@app.get("/v1/identities/changes")
def identity_changes(since: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=1000),
                     device: Device = Depends(current_device)):
    with db() as conn:
        rows = conn.execute(
            """SELECT id, name, embedding, updated_at, created_at, deleted, origin_device, change_seq,
                      address, remarks, person_number, extra_embeddings
               FROM identities WHERE site_id = ? AND change_seq > ? ORDER BY change_seq LIMIT ?""",
            (device.site_id, since, limit)).fetchall()
    items = [
        {"id": r["id"], "name": r["name"],
         "embedding": None if r["embedding"] is None else base64.b64encode(bytes(r["embedding"])).decode("ascii"),
         "updated_at": _iso(r["updated_at"]), "created_at": _iso(r["created_at"]),
         "deleted": bool(r["deleted"]), "address": r["address"] or "", "remarks": r["remarks"] or "",
         "person_number": r["person_number"],
         "extra_embeddings": None if r["extra_embeddings"] is None
         else base64.b64encode(bytes(r["extra_embeddings"])).decode("ascii")}
        for r in rows if r["origin_device"] != device.id
    ]
    return {"items": items, "next": rows[-1]["change_seq"] if rows else since, "more": len(rows) == limit}


# ---- sightings ----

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
        seen = item.seen_at if item.seen_at.tzinfo else item.seen_at.replace(tzinfo=timezone.utc)
        if seen > now + timedelta(days=1) or seen < now - timedelta(days=800):
            rejected.append(str(item.id))
        else:
            ok.append((item, seen))
    with db(write=True) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO sightings (id, site_id, device_id, person_id, seen_at, similarity, received_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(str(s.id), device.site_id, device.id, s.person_id, _ts(seen), s.similarity, _ts(now))
             for s, seen in ok])
    return {"accepted": [str(s.id) for s, _ in ok], "rejected": rejected}


@app.get("/v1/sightings/changes")
def sighting_changes(since: int = Query(0, ge=0), limit: int = Query(2000, ge=1, le=5000),
                     min_seen_at: datetime | None = None, device: Device = Depends(current_device)):
    floor = None if min_seen_at is None else _ts(min_seen_at)
    with db() as conn:
        rows = conn.execute(
            """SELECT id, seq, person_id, device_id, seen_at, similarity FROM sightings
               WHERE site_id = ? AND seq > ? AND device_id <> ? AND (? IS NULL OR seen_at >= ?)
               ORDER BY seq LIMIT ?""", (device.site_id, since, device.id, floor, floor, limit)).fetchall()
    return {"items": [{"id": r["id"], "person_id": r["person_id"], "device_id": r["device_id"],
                       "seen_at": _iso(r["seen_at"]), "similarity": r["similarity"]} for r in rows],
            "next": rows[-1]["seq"] if rows else since, "more": len(rows) == limit}


# ---- merged attendance ----

@app.get("/v1/attendance")
def attendance(day: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"), device: Device = Depends(current_device)):
    try:
        d = datetime.fromisoformat(day).date()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Bad date.") from exc
    with db() as conn:
        tz = ZoneInfo(conn.execute("SELECT timezone FROM sites WHERE id = ?", (device.site_id,)).fetchone()["timezone"])
        start, end = _day_bounds(tz, d)
        s_, e_ = _ts(start), _ts(end)
        sight = conn.execute(
            "SELECT person_id, seen_at, device_id FROM sightings WHERE site_id = ? AND seen_at >= ? AND seen_at < ? "
            "ORDER BY person_id, seen_at", (device.site_id, s_, e_)).fetchall()
        people = {r["id"]: r for r in conn.execute(
            "SELECT id, name, person_number, COALESCE(address, '') AS address FROM identities WHERE site_id = ?",
            (device.site_id,))}
        dev = {r["id"]: r for r in conn.execute(
            "SELECT id, name, COALESCE(branch, '') AS branch, COALESCE(address, '') AS address FROM devices "
            "WHERE site_id = ?", (device.site_id,))}
        registered = conn.execute(
            "SELECT id, name, person_number, COALESCE(address, '') AS address FROM identities "
            "WHERE site_id = ? AND deleted = 0 AND created_at < ? ORDER BY name", (device.site_id, e_)).fetchall()

    agg = {}
    for r in sight:
        t = _dt(r["seen_at"])
        a = agg.get(r["person_id"])
        if a is None:
            agg[r["person_id"]] = {"first": t, "last": t, "visits": 1, "devs": {r["device_id"]}}
        else:
            if (t - a["last"]).total_seconds() >= VISIT_GAP_SECONDS:
                a["visits"] += 1
            a["last"] = t
            a["devs"].add(r["device_id"])

    present = []
    for pid, a in sorted(agg.items(), key=lambda kv: (kv[1]["first"], kv[0])):
        p = people.get(pid)
        seconds = int((a["last"] - a["first"]).total_seconds())
        places = sorted(({"computer": dev[x]["name"], "branch": dev[x]["branch"], "address": dev[x]["address"]}
                         for x in a["devs"] if x in dev), key=lambda z: z["computer"])
        present.append({
            "person_id": pid, "number": p["person_number"] if p else None,
            "name": (p["name"] if p else None) or pid, "address": p["address"] if p else "",
            "duration": _duration(seconds), "places": places,
            "first_seen": a["first"].astimezone(tz).strftime("%Y-%m-%dT%H:%M:%S"),
            "last_seen": a["last"].astimezone(tz).strftime("%Y-%m-%dT%H:%M:%S"),
            "visits": a["visits"], "devices": len(a["devs"]), "seconds": seconds,
            "hours": round(seconds / 3600, 2)})
    absent = [{"person_id": r["id"], "number": r["person_number"], "name": r["name"], "address": r["address"]}
              for r in registered if r["id"] not in agg]
    return {"day": day, "site_id": device.site_id, "present": present, "absent": absent,
            "registered_count": len(registered)}
