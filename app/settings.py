"""Settings for this computer and time helpers.

Values come from environment variables or from a file named `facialiq.env`
in the backend folder (one KEY=VALUE per line). See facialiq.env.example.
All times are stored in UTC; the site's own time zone is used only to decide
which calendar day a sighting belongs to and to show times on screen.
"""

import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = BACKEND_ROOT / "facialiq.env"


def _read_env_file():
    if not ENV_FILE.is_file():
        return
    for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        # Real environment variables win over the file.
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_read_env_file()


def _get(name, default=""):
    return os.environ.get(name, default).strip()


# Which site (building / branch) this computer belongs to. This computer
# keeps and recognises only the people of its own site.
SITE_ID = _get("FACIALIQ_SITE_ID", "default")
# IANA name such as "Asia/Colombo". Empty = this computer's own time zone.
SITE_TIMEZONE = _get("FACIALIQ_SITE_TIMEZONE")

# Cloud sync. Leave CLOUD_URL empty to run fully offline / stand-alone.
CLOUD_URL = _get("FACIALIQ_CLOUD_URL").rstrip("/")
DEVICE_KEY = _get("FACIALIQ_DEVICE_KEY")
SYNC_INTERVAL_SECONDS = max(5, int(_get("FACIALIQ_SYNC_INTERVAL", "30")))
# On the first sync only the last N days of other computers' sightings are fetched.
PULL_DAYS = int(_get("FACIALIQ_PULL_DAYS", "35"))

# Where this computer is: shown in the cloud next to the people it recognises.
BRANCH = _get("FACIALIQ_BRANCH")[:200]
COMPUTER_ADDRESS = _get("FACIALIQ_COMPUTER_ADDRESS")[:300]

# Each person belongs to the branch where they were registered (their home
# branch). A branch holds at most this many registered people.
BRANCH_CAPACITY = max(1, int(_get("FACIALIQ_BRANCH_CAPACITY", "2000")))
# People from other branches who were recognised here (asked from the cloud)
# are kept in a small visitor folder; the least recently seen is removed when full.
VISITOR_CAPACITY = max(1, int(_get("FACIALIQ_VISITOR_CAPACITY", "500")))
# 1 = download everyone of the site instead of only this branch's people.
DOWNLOAD_ALL = _get("FACIALIQ_DOWNLOAD_ALL", "0") == "1"
# 0 = never ask the cloud about an unknown face.
CLOUD_LOOKUP = _get("FACIALIQ_CLOUD_LOOKUP", "1") != "0"

# Optional override of where the SQLite file lives (used by tests).
DB_FILE_OVERRIDE = _get("FACIALIQ_DB_FILE")
# Optional folder for the registered people's photos. Empty = storage/registered_faces
# inside the project. Give every branch that runs from the same project its own folder.
STORAGE_DIR_OVERRIDE = _get("FACIALIQ_STORAGE_DIR")

# Same person seen again within this many seconds is not stored again.
SIGHTING_MIN_INTERVAL_SECONDS = int(_get("FACIALIQ_SIGHTING_INTERVAL", "30"))
# A registration whose face matches an existing person this closely is refused.
DUPLICATE_FACE_SIMILARITY = float(_get("FACIALIQ_DUPLICATE_SIMILARITY", "0.60"))

# ---- speed and quality (all optional) -------------------------------------

def _float(name, default):
    try:
        return float(_get(name, str(default)))
    except ValueError:
        return float(default)


def _int(name, default):
    try:
        return int(float(_get(name, str(default))))
    except ValueError:
        return int(default)


# Size the face detector works at (multiple of 32). Smaller = faster on CPU,
# but faces far from the camera are found less often. 640 was the old value.
DET_SIZE = max(160, min(960, (_int("FACIALIQ_DET_SIZE", 320) // 32) * 32))

# Frames of poor quality are skipped before the slow steps (anti-spoofing,
# attendance) and are explained to the person on screen.
QUALITY_CHECK = _get("FACIALIQ_QUALITY_CHECK", "1") != "0"
# Registration needs exactly one person in the picture. Another face counts as
# a second person when its shorter side is at least this many pixels (so a tiny
# face far in the background does not block registration). 0 turns the check off.
REG_OTHER_FACE_PIXELS = _int("FACIALIQ_REG_OTHER_FACE_PIXELS", 50)
MIN_FACE_PIXELS = _int("FACIALIQ_MIN_FACE_PIXELS", 60)       # shorter side of the face box
MIN_DETECTION_SCORE = _float("FACIALIQ_MIN_DETECTION_SCORE", 0.5)
MIN_SHARPNESS = _float("FACIALIQ_MIN_SHARPNESS", 25.0)      # lower = blurrier
MIN_BRIGHTNESS = _float("FACIALIQ_MIN_BRIGHTNESS", 45.0)    # 0..255
MAX_BRIGHTNESS = _float("FACIALIQ_MAX_BRIGHTNESS", 225.0)
MAX_TURN = _float("FACIALIQ_MAX_TURN", 0.55)                # 0 = facing the camera

# The best match must beat the second-best person by this much when both
# pass the threshold; otherwise the answer is "two people look alike".
MATCH_MARGIN = _float("FACIALIQ_MATCH_MARGIN", 0.05)

# Registration takes up to this many photos (different angles) per person.
MAX_PHOTOS = 5
# Every registration photo must look like the same person as the average of
# all of them, at least this much (a different person scores far lower).
PHOTO_CONSISTENCY = _float("FACIALIQ_PHOTO_CONSISTENCY", 0.35)
# Recognition compares against every stored photo of a person (best one wins).
# 0 = only the average of the photos: 1 vector per person, less memory.
USE_ALL_PHOTOS = _get("FACIALIQ_USE_ALL_PHOTOS", "1") != "0"

# Strict anti-spoofing: higher "real" score and more frames in a row.
STRICT_ANTISPOOF = _get("FACIALIQ_STRICT_ANTISPOOF", "0") == "1"


# ---- time helpers --------------------------------------------------------

def _tz():
    if not SITE_TIMEZONE:
        return None
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(SITE_TIMEZONE)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Time zone '{SITE_TIMEZONE}' is not available ({exc}). "
            "Use a name like Asia/Colombo and run: pip install tzdata"
        ) from exc


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso_utc(moment):
    """datetime -> '2026-11-17T09:00:00Z' (UTC)."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_utc_ms(moment=None):
    moment = (moment or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def parse_utc(text):
    value = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def local_to_utc(naive):
    """A naive datetime meant in the site's local time -> aware UTC."""
    tz = _tz()
    aware = naive.replace(tzinfo=tz) if tz else naive.astimezone()
    return aware.astimezone(timezone.utc)


def to_local_iso(utc_text):
    """UTC text -> local wall-clock text without zone ('2026-11-17T14:30:00')."""
    moment = parse_utc(utc_text)
    tz = _tz()
    local = moment.astimezone(tz) if tz else moment.astimezone()
    return local.strftime("%Y-%m-%dT%H:%M:%S")


def local_day_bounds(day):
    """A site-local calendar day -> (start, end) as UTC text, end exclusive."""
    if isinstance(day, str):
        day = date.fromisoformat(day)
    start = local_to_utc(datetime.combine(day, time.min))
    end = local_to_utc(datetime.combine(day + timedelta(days=1), time.min))
    return iso_utc(start), iso_utc(end)


def local_today():
    tz = _tz()
    return (datetime.now(tz) if tz else datetime.now()).date()
