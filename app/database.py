
import logging
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager

import numpy as np

from app import settings

logger = logging.getLogger("facialiq")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_DIR = PROJECT_ROOT / "storage" / "registered_faces"
DATABASE_DIR = PROJECT_ROOT / "storage" / "database"
DATABASE_FILE = DATABASE_DIR / "facialiq.db"

if settings.DB_FILE_OVERRIDE:
    DATABASE_FILE = Path(settings.DB_FILE_OVERRIDE)
    DATABASE_DIR = DATABASE_FILE.parent

if settings.STORAGE_DIR_OVERRIDE:
    STORAGE_DIR = Path(settings.STORAGE_DIR_OVERRIDE).expanduser().resolve()


def stored_path(path):
    """Text saved in the database for a file: relative to the project when the
    file is inside it (as always), otherwise the full path. Both read back with
    PROJECT_ROOT / text, because joining an absolute path keeps it."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)



@contextmanager
def get_connection():
    """Yield a SQLite connection and always close it."""
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_FILE,
        timeout=10,
    )

    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")

        with connection:
            yield connection
    finally:
        connection.close()


_IDENTITY_COLUMNS = {
    # 512 float32 values, unit length. NULL for a deleted person.
    "embedding": "BLOB",
    "site_id": "TEXT",
    # UTC time of the last change; the newest change wins when merging.
    "updated_at": "TEXT",
    # A deleted person stays as a "tombstone" so the delete can sync.
    "deleted": "INTEGER NOT NULL DEFAULT 0",
    # 1 = changed here and not yet uploaded to the cloud.
    "dirty": "INTEGER NOT NULL DEFAULT 0",
    "origin_device": "TEXT",
    "sync_status": "TEXT",
    # Optional details typed at registration (plain text).
    "address": "TEXT",
    "remarks": "TEXT",
    # The branch this person belongs to (where they were registered).
    "home_branch": "TEXT",
    # Short whole number shown to people (1, 2, 3 ...). Unique per site; the
    # cloud fixes a clash between two computers when they sync.
    "person_number": "INTEGER",
    # The individual photos' embeddings (1 to 5 vectors of 512 float32, joined
    # together). `embedding` holds their average, which the cloud uses.
    "extra_embeddings": "BLOB",
}


# Where a sighting happened (branch, address and name of the computer that saw the person).
_SIGHTING_COLUMNS = {
    "place_branch": "TEXT NOT NULL DEFAULT ''",
    "place_address": "TEXT NOT NULL DEFAULT ''",
    "place_computer": "TEXT NOT NULL DEFAULT ''",
}


def _create_tables(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS identities (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            image_path TEXT NOT NULL,
            embedding_path TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            )
        )
        """
    )

    # Old per-day table. No longer written; its rows are converted into
    # sightings once (see _migrate_old_attendance) and then left untouched.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            person_id TEXT NOT NULL,
            person_name TEXT NOT NULL,
            day TEXT NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            visits INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (person_id, day)
        )
        """
    )

    # Every time a registered person was seen. Append-only, so data from
    # many computers can be merged by simply taking the union of the ids.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sightings (
            id TEXT PRIMARY KEY,
            person_id TEXT NOT NULL,
            device_id TEXT NOT NULL,
            site_id TEXT NOT NULL,
            seen_at TEXT NOT NULL,
            similarity REAL,
            synced INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_sightings_seen ON sightings (seen_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_sightings_person ON sightings (person_id, seen_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_sightings_pending ON sightings (synced) WHERE synced = 0"
    )

    connection.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )

    # People of other branches recognised here (via the cloud). A local copy
    # only: never uploaded, never counted as registered, limited in size.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS visitors (
            person_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            person_number INTEGER,
            home_branch TEXT,
            embedding BLOB NOT NULL,
            extra_embeddings BLOB,
            address TEXT,
            remarks TEXT,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            hits INTEGER NOT NULL DEFAULT 1
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_visitors_last ON visitors (last_seen)"
    )
    # Names of visitors ever seen here (no face data, never limited), so the
    # attendance history still shows who a removed visitor was and where they belong.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS visitor_names (
            person_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            person_number INTEGER,
            home_branch TEXT
        )
        """
    )

    # Times a registered person's face was recognised but judged fake.
    # Kept on this computer only (not synced).
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS spoof_events (
            id TEXT PRIMARY KEY,
            seen_at TEXT NOT NULL,
            site_id TEXT NOT NULL,
            device_id TEXT NOT NULL,
            person_id TEXT,
            person_name TEXT,
            similarity REAL,
            real_score REAL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_spoof_seen ON spoof_events (seen_at)"
    )


def _ensure_columns(connection):
    existing = {
        row["name"] for row in connection.execute("PRAGMA table_info(identities)")
    }
    for name, ddl in _IDENTITY_COLUMNS.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE identities ADD COLUMN {name} {ddl}")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_identities_dirty ON identities (dirty) WHERE dirty = 1"
    )
    sighting_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(sightings)")
    }
    for name, ddl in _SIGHTING_COLUMNS.items():
        if name not in sighting_columns:
            connection.execute(f"ALTER TABLE sightings ADD COLUMN {name} {ddl}")


def get_meta(connection, key, default=None):
    row = connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(connection, key, value):
    connection.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, str(value)),
    )


def get_device_id():
    """A random id that identifies this computer. Created once and kept."""
    with get_connection() as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        device_id = get_meta(connection, "device_id")
        if not device_id:
            device_id = uuid.uuid4().hex
            set_meta(connection, "device_id", device_id)
        return device_id


def vector_to_blob(vector):
    return np.asarray(vector, dtype="<f4").reshape(-1).tobytes()


def vectors_to_blob(vectors):
    """Several 512-number vectors -> one blob."""
    matrix = np.asarray(vectors, dtype="<f4").reshape(-1, 512)
    return matrix.tobytes()


def blob_to_vectors(blob):
    """The inverse of vectors_to_blob: a (n, 512) array, n >= 1."""
    matrix = np.frombuffer(blob, dtype="<f4")
    if matrix.size == 0 or matrix.size % 512 != 0 or matrix.size // 512 > 8:
        raise ValueError("Stored photo embeddings have the wrong size.")
    return matrix.reshape(-1, 512)


def blob_to_vector(blob):
    vector = np.frombuffer(blob, dtype="<f4")
    if vector.shape != (512,):
        raise ValueError("Stored embedding has the wrong size.")
    return vector


def _migrate_legacy_embeddings(connection, device_id):
    """Move embeddings that only exist as .npy files into the database."""
    rows = connection.execute(
        """
        SELECT id, embedding_path, created_at FROM identities
        WHERE deleted = 0 AND embedding IS NULL AND embedding_path != ''
        """
    ).fetchall()

    moved = 0
    for row in rows:
        path = PROJECT_ROOT / row["embedding_path"]
        try:
            vector = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32).reshape(-1)
            norm = np.linalg.norm(vector)
            if vector.shape != (512,) or not np.isfinite(norm) or norm == 0:
                raise ValueError("bad embedding")
        except (OSError, ValueError) as exc:
            logger.warning("Skipping embedding of %s: %s", row["id"], exc)
            continue

        connection.execute(
            """
            UPDATE identities
            SET embedding = ?, site_id = COALESCE(site_id, ?),
                updated_at = COALESCE(updated_at, ?),
                origin_device = COALESCE(origin_device, ?), dirty = 1
            WHERE id = ?
            """,
            (
                vector_to_blob(vector / norm),
                settings.SITE_ID,
                row["created_at"],
                device_id,
                row["id"],
            ),
        )
        moved += 1

    # Rows of the new kind that still lack a site (should not happen).
    connection.execute(
        "UPDATE identities SET site_id = ? WHERE site_id IS NULL", (settings.SITE_ID,)
    )
    connection.execute(
        "UPDATE identities SET updated_at = created_at WHERE updated_at IS NULL"
    )
    return moved


def _migrate_old_attendance(connection, device_id):
    """Turn old first/last-seen rows into sightings (once)."""
    if get_meta(connection, "attendance_migrated") == "1":
        return 0

    from datetime import datetime

    rows = connection.execute(
        "SELECT person_id, first_seen, last_seen FROM attendance"
    ).fetchall()

    added = 0
    for row in rows:
        for stamp in {row["first_seen"], row["last_seen"]}:
            try:
                utc = settings.iso_utc(settings.local_to_utc(datetime.fromisoformat(stamp)))
            except ValueError:
                continue
            # A fixed id makes a repeated migration harmless.
            sighting_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{device_id}/{row['person_id']}/{utc}"))
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO sightings
                    (id, person_id, device_id, site_id, seen_at, similarity, synced)
                VALUES (?, ?, ?, ?, ?, NULL, 0)
                """,
                (sighting_id, row["person_id"], device_id, settings.SITE_ID, utc),
            )
            added += cursor.rowcount

    set_meta(connection, "attendance_migrated", "1")
    return added


def current_branch():
    """This computer's branch: what was typed on the Overview page, else facialiq.env."""
    with get_connection() as connection:
        value = get_meta(connection, "computer_branch")
    return " ".join((settings.BRANCH if value is None else value).split())


def current_place():
    """(branch, address) of this computer, as typed on the System page, else facialiq.env."""
    with get_connection() as connection:
        branch = get_meta(connection, "computer_branch")
        address = get_meta(connection, "computer_address")
    return (
        " ".join((settings.BRANCH if branch is None else branch).split()),
        " ".join((settings.COMPUTER_ADDRESS if address is None else address).split()),
    )


def backfill_sighting_places():
    """Sightings made on this computer before places were recorded get this computer's
    current branch and address."""
    branch, address = current_place()
    if not branch and not address:
        return 0
    device_id = get_device_id()
    with get_connection() as connection:
        before = connection.total_changes
        connection.execute(
            "UPDATE sightings SET place_branch = ?, place_address = ? "
            "WHERE device_id = ? AND place_branch = '' AND place_address = ''",
            (branch, address, device_id),
        )
        return connection.total_changes - before


def backfill_home_branch(branch=None):
    """People registered on this computer before home branches existed get this
    computer's branch (and are uploaded once so the cloud learns it)."""
    branch = current_branch() if branch is None else branch
    if not branch:
        return 0
    with get_connection() as connection:
        return connection.execute(
            "UPDATE identities SET home_branch = ?, dirty = 1 "
            "WHERE (home_branch IS NULL OR home_branch = '') AND deleted = 0 AND origin_device = ?",
            (branch, get_device_id()),
        ).rowcount


def visitor_count():
    with get_connection() as connection:
        return connection.execute("SELECT COUNT(*) FROM visitors").fetchone()[0]


def branch_count(branch):
    """Registered people of a branch on this computer (any capitalisation)."""
    with get_connection() as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM identities WHERE deleted = 0 AND lower(COALESCE(home_branch, '')) = lower(?)",
            (branch,),
        ).fetchone()[0]


def _assign_missing_numbers(connection):
    """Give every person without a number the next free one (oldest first).

    Existing people are numbered once, in the order they were registered.
    Their `updated_at` is not touched; they are only marked for upload so the
    cloud learns the numbers.
    """
    rows = connection.execute(
        "SELECT id FROM identities WHERE person_number IS NULL ORDER BY created_at, id"
    ).fetchall()
    if not rows:
        return 0

    next_number = (
        connection.execute("SELECT COALESCE(MAX(person_number), 0) FROM identities").fetchone()[0] + 1
    )
    for row in rows:
        connection.execute(
            "UPDATE identities SET person_number = ?, dirty = 1 WHERE id = ?",
            (next_number, row["id"]),
        )
        next_number += 1
    return len(rows)


def initialize_database():
    """Create or upgrade all tables. Safe to run on every start."""
    with get_connection() as connection:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        _create_tables(connection)
        _ensure_columns(connection)

    device_id = get_device_id()

    with get_connection() as connection:
        moved = _migrate_legacy_embeddings(connection, device_id)
        added = _migrate_old_attendance(connection, device_id)
        numbered = _assign_missing_numbers(connection)
        if numbered:
            logger.info("Gave a person number to %s existing people", numbered)

    homed = backfill_home_branch()
    if homed:
        logger.info("Set the home branch of %s existing people", homed)
    placed = backfill_sighting_places()
    if placed:
        logger.info("Recorded the place of %s earlier sightings", placed)

    if moved or added:
        logger.info(
            "Upgraded data: %s embeddings moved into the database, %s sightings created from old attendance",
            moved,
            added,
        )


def migrate_registry():
    """
    Import existing registry records into SQLite.

    Existing files and registry.json are not modified.
    Existing database records are not overwritten.
    """
    initialize_database()

    registry_file = STORAGE_DIR / "registry.json"

    if not registry_file.exists():
        raise FileNotFoundError(
            f"Existing registry not found: {registry_file}"
        )

    import json

    with registry_file.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    identities = registry.get("identities", [])

    with get_connection() as connection:
        for person in identities:
            person_id = person["id"]
            name = person["name"]
            image_path = person["image_path"]
            embedding_path = person["embedding_path"]

            # Validate existing files before importing a record.
            absolute_image = PROJECT_ROOT / image_path
            absolute_embedding = PROJECT_ROOT / embedding_path

            if not absolute_image.is_file():
                raise FileNotFoundError(
                    f"Image file missing for {person_id}: "
                    f"{absolute_image}"
                )

            if not absolute_embedding.is_file():
                raise FileNotFoundError(
                    f"Embedding file missing for {person_id}: "
                    f"{absolute_embedding}"
                )

            connection.execute(
                """
                INSERT OR IGNORE INTO identities (
                    id, name, image_path, embedding_path
                )
                VALUES (?, ?, ?, ?)
                """,
                (person_id, name, image_path, embedding_path),
            )

    return len(identities)


def list_database_identities():
    """Return identity metadata without exposing it to public APIs."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, name, image_path, embedding_path, created_at, person_number,
                   CASE WHEN extra_embeddings IS NULL THEN 1 ELSE length(extra_embeddings) / 2048 END AS photos,
                   COALESCE(address, '') AS address, COALESCE(remarks, '') AS remarks,
                   COALESCE(home_branch, '') AS home_branch
            FROM identities
            WHERE deleted = 0
            ORDER BY person_number, created_at, id
            """
        ).fetchall()

    return [dict(row) for row in rows]
