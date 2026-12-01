# FacialIQ: offline-first, multi-computer, cloud sync

## How it works

```
 Computer A (site X) ─┐                                   ┌─ PostgreSQL + pgvector
 Computer B (site X) ─┼── sync whenever internet is up ──►│   people, vectors, all sightings
 Computer C (site Y) ─┘      (hub and spoke)              └─  (merged from every computer)
```

* **Every computer works alone.** It keeps its own SQLite database and a vector
  index of the people of **its own site**, so recognition and attendance work
  with no internet.
* **Attendance is stored as sightings**: one row = *person P was seen at time T
  by computer D*, with a unique id. Rows are never edited, so merging data from
  many computers is just "take all rows, ignore ids already present". First
  seen, last seen, visits and hours worked are calculated from them.
* **Sync** (every 30 s, in the background): upload new people and sightings →
  download what the other computers of the same site did. A dropped connection
  loses nothing; the next round continues. Repeating a round is harmless.
* **People:** the newest change wins. A deleted person travels as a "tombstone"
  so the deletion reaches every computer.
* **Sites are isolated.** A computer only receives the people and sightings of
  its own site.

## What is in the box

| Where | What |
|---|---|
| `backend/` | The app on each computer (FastAPI). New: `settings.py`, `services/vectorstore.py`, `gallery.py`, `sync.py`; attendance now uses sightings |
| `cloud_service/` | The cloud: FastAPI + PostgreSQL/pgvector, Docker files, schema |
| `frontend/` | Shows sync status ("Cloud online · 3 waiting") and a **Sync now** button |

## 1. Set up the cloud (once)

Needs Docker (or any PostgreSQL 15+ with the `vector` extension).

```
cd cloud_service
# create a file named .env containing two long random secrets:
#   POSTGRES_PASSWORD=...
#   ADMIN_TOKEN=...
docker compose up -d
```

Put an **HTTPS** reverse proxy in front of port 8080 (for example Caddy:
`facialiq.example.com { reverse_proxy localhost:8080 }`). Face data must not
travel unencrypted.

If you already own a cloud database, give the service its address instead:
set `DATABASE_URL=postgresql://user:password@host:5432/dbname` and run
`pip install -r requirements.txt` then `uvicorn main:app --host 0.0.0.0 --port 8080`.
The service creates its own tables on start.

## 2. Create a site and a key for each computer (PowerShell)

```powershell
$cloud = "https://facialiq.example.com"
$h = @{ "X-Admin-Token" = "YOUR_ADMIN_TOKEN" }

Invoke-RestMethod -Method Post -Uri "$cloud/v1/admin/sites" -Headers $h -ContentType "application/json" `
  -Body '{"id":"colombo-hq","name":"Colombo HQ","timezone":"Asia/Colombo"}'

Invoke-RestMethod -Method Post -Uri "$cloud/v1/admin/devices" -Headers $h -ContentType "application/json" `
  -Body '{"site_id":"colombo-hq","name":"Front door PC"}'
```

The second command prints a `device_key`. **It is shown once**; only a hash is
stored. Make one per computer. Lost or stolen computer:
`POST /v1/admin/devices/<device_id>/revoke` locks it out at once.

## 3. Set up each computer

1. `pip install -r backend/requirements.txt` (adds `faiss-cpu` and `tzdata`).
2. Copy `backend/facialiq.env.example` to `backend/facialiq.env` and fill in the
   site id, time zone, cloud address and that computer's key.
3. Start the backend as usual. On first start it upgrades the database
   automatically:
   * embeddings in `embedding.npy` files are copied into the database (the files stay as a backup),
   * old attendance rows become sightings,
   * existing people are queued for upload.

   **Make a backup of the `storage` folder before the first start.**
4. Open the app: the top bar shows **Cloud online / offline · N waiting**.
   The Overview page shows the details and **Sync now**.

No cloud yet? Leave `FACIALIQ_CLOUD_URL` empty. Everything works stand-alone and
syncs later, once you add the address and key; nothing is lost.

## Things that behave differently now

* New people get an id such as `Asha_Perera_3f9c...`, so two computers can never
  clash. The same **name** may be registered twice (two real people), but the
  same **face** twice is refused ("already looks registered as ...").
* Deleting a person keeps a hidden record (name only, no face data) so the
  deletion can sync and old attendance keeps its name.
* A person registered on another computer appears here after the next sync, but
  **without a photo** (photos stay on the computer that took them). Recognition
  does not need the photo.
* The Hours column and CSV are calculated from sightings. One sighting is stored
  per person every 30 s, so "last seen" can lag by up to 30 s.

## Scale

**On each computer** the registered people of the site are held in a vector
index in memory. The default is an **exact** search (FAISS), which always finds
the true best match. Measured with 512-number vectors on a small 2-core server:

| People in the site | Search time (exact) | Notes |
|---|---|---|
| 100,000 | about 17 ms | memory about 200 MB |
| 1,000,000 | about 175 ms | memory about 2 GB; the face model itself needs about 500 ms per frame, so this is acceptable |

More CPU cores make it faster. A site rarely has anywhere near this many people.

*Approximate search (optional, off by default).* Set `FACIALIQ_ANN_THRESHOLD=300000`
to use an HNSW graph above that size. Search drops to about 1-2 ms, but:
building the graph is slow (about 1 minute for 100,000 and about 4.5 minutes for
500,000 on the test server, repeated every time the backend starts), and it
can miss the true match. In my test on random vectors it found the right person
in 200 of 200 searches at 100,000 people with a high search effort, but only
117 of 200 at 500,000 with the default build settings. Test it on your own
faces and keep the exact search unless you really need the speed.

**In the cloud** the full set lives in PostgreSQL. Searching there is only used
to spot duplicate registrations. It is an exact search inside one site, measured
at about 230 ms per registration for a site of 50,000 people, and it grows in
step with the size of the site (a site of a million people would need that check
moved to a background job). Sightings are indexed by site and time. For hundreds of
millions of sightings, partition the `sightings` table by month.

One cloud instance serves many sites and computers; sync is batched (up to
2,000 sightings per request).

## Limits you should know

* **Cross-site recognition is not offline.** A computer only knows the people of
  its own site. A person from another site is "unknown" there.
* **Clocks matter.** Times come from each computer's clock. The app warns when a
  computer's clock differs from the cloud by more than 2 minutes, and the cloud
  refuses sightings dated more than a day in the future.
* **Same id, different face** (possible only for registrations made *before*
  this upgrade, which used name-based ids): the cloud keeps the first and flags
  the second as a conflict (shown on the Overview page) instead of overwriting.
* **No user accounts.** Access is by per-computer key plus one admin token. Keep
  the admin token secret and use HTTPS.
* **Privacy.** Face embeddings are biometric data. Get consent, restrict access
  to the cloud, encrypt disks and backups, and follow your local law (for
  example GDPR).
* **Backups:** `pg_dump` for the cloud; copy the `storage` folder on each computer.
