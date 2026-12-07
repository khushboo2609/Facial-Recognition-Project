-- FacialIQ cloud database (PostgreSQL 15+ with the pgvector extension).
-- Safe to run repeatedly.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sites (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    timezone    TEXT NOT NULL DEFAULT 'UTC',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per computer. Only a SHA-256 of its secret key is stored.
CREATE TABLE IF NOT EXISTS devices (
    id           TEXT PRIMARY KEY,
    site_id      TEXT NOT NULL REFERENCES sites(id),
    name         TEXT NOT NULL,
    key_hash     TEXT NOT NULL UNIQUE,
    revoked      BOOLEAN NOT NULL DEFAULT false,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ
);

-- Where each computer is (set from the computer's own settings).
ALTER TABLE devices ADD COLUMN IF NOT EXISTS branch  TEXT;
ALTER TABLE devices ADD COLUMN IF NOT EXISTS address TEXT;

CREATE SEQUENCE IF NOT EXISTS identity_change_seq;

-- Registered people. A deleted person stays as a tombstone (deleted = true,
-- embedding NULL) so that every computer learns about the deletion.
CREATE TABLE IF NOT EXISTS identities (
    id            TEXT PRIMARY KEY,
    site_id       TEXT NOT NULL REFERENCES sites(id),
    name          TEXT NOT NULL,
    embedding     vector(512),
    updated_at    TIMESTAMPTZ NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL,
    deleted       BOOLEAN NOT NULL DEFAULT false,
    origin_device TEXT,
    change_seq    BIGINT NOT NULL DEFAULT nextval('identity_change_seq')
);
CREATE INDEX IF NOT EXISTS idx_identities_site_seq ON identities (site_id, change_seq);

-- Optional details typed at registration (added in a later version).
ALTER TABLE identities ADD COLUMN IF NOT EXISTS address TEXT;
ALTER TABLE identities ADD COLUMN IF NOT EXISTS remarks TEXT;

-- Short whole number shown to people, unique per site (kept by the service).
ALTER TABLE identities ADD COLUMN IF NOT EXISTS person_number INTEGER;
CREATE INDEX IF NOT EXISTS idx_identities_site_number ON identities (site_id, person_number);

-- The individual photos' vectors of a person (1 to 5 of 512 float32 joined
-- together). `embedding` is their average and is what duplicates are found by.
ALTER TABLE identities ADD COLUMN IF NOT EXISTS extra_embeddings BYTEA;

-- People that arrived without a number (from computers on an older version)
-- get the next free number of their site, oldest first. No-op when none lack one.
WITH base AS (
    SELECT site_id, COALESCE(MAX(person_number), 0) AS top FROM identities GROUP BY site_id
), todo AS (
    SELECT id, site_id, row_number() OVER (PARTITION BY site_id ORDER BY created_at, id) AS rn
    FROM identities WHERE person_number IS NULL
)
UPDATE identities i SET person_number = todo.rn + base.top
FROM todo JOIN base ON base.site_id = todo.site_id
WHERE i.id = todo.id;

-- Every sighting from every computer. Never edited; duplicates are ignored by id.
CREATE TABLE IF NOT EXISTS sightings (
    id          UUID PRIMARY KEY,
    seq         BIGSERIAL,
    site_id     TEXT NOT NULL,
    device_id   TEXT NOT NULL,
    person_id   TEXT NOT NULL,
    seen_at     TIMESTAMPTZ NOT NULL,
    similarity  REAL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_sightings_site_seq  ON sightings (site_id, seq);
CREATE INDEX IF NOT EXISTS idx_sightings_site_seen ON sightings (site_id, seen_at);

-- The same face registered under two ids. A person decides what to do.
CREATE TABLE IF NOT EXISTS duplicate_candidates (
    id          BIGSERIAL PRIMARY KEY,
    site_id     TEXT NOT NULL,
    identity_a  TEXT NOT NULL,
    identity_b  TEXT NOT NULL,
    similarity  REAL NOT NULL,
    detected_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    status      TEXT NOT NULL DEFAULT 'open',
    UNIQUE (identity_a, identity_b)
);

-- Two computers used the same id for different faces.
CREATE TABLE IF NOT EXISTS identity_conflicts (
    id          BIGSERIAL PRIMARY KEY,
    identity_id TEXT NOT NULL,
    device_id   TEXT NOT NULL,
    detail      TEXT NOT NULL,
    detected_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- A random id of this cloud. Computers compare it to detect that they now talk
-- to a different (new or replaced) cloud and then re-send everything.
CREATE TABLE IF NOT EXISTS cloud_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO cloud_info (key, value) VALUES ('cloud_id', md5(random()::text || clock_timestamp()::text))
ON CONFLICT (key) DO NOTHING;

-- The branch each person belongs to (where they were registered).
ALTER TABLE identities ADD COLUMN IF NOT EXISTS home_branch TEXT;
CREATE INDEX IF NOT EXISTS idx_identities_branch ON identities (site_id, lower(home_branch));

-- The activity log shown on the dashboard (the service keeps the last 5000 lines).
CREATE TABLE IF NOT EXISTS events (
    id        BIGSERIAL PRIMARY KEY,
    ts        TIMESTAMPTZ NOT NULL DEFAULT now(),
    site_id   TEXT,
    device_id TEXT,
    kind      TEXT NOT NULL,
    detail    TEXT NOT NULL
);
