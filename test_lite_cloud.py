"""Smoke tests for the lite cloud. Need no camera, models or Docker.
Skipped automatically when fastapi/httpx/numpy or the cloud_service_lite folder are missing."""
import base64
import os
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
np = pytest.importorskip("numpy")

LITE = next((p for p in (Path(__file__).resolve().parent / "cloud_service_lite",
                         Path(__file__).resolve().parent.parent / "cloud_service_lite") if p.is_dir()), None)
if LITE is None:
    pytest.skip("cloud_service_lite folder not found", allow_module_level=True)


@pytest.fixture()
def client():
    os.environ["CLOUD_DB"] = str(Path(tempfile.mkdtemp()) / "c.db")
    os.environ["ADMIN_TOKEN"] = "adm"
    sys.path.insert(0, str(LITE))
    sys.modules.pop("main", None)
    import main
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        yield c
    sys.path.remove(str(LITE))
    sys.modules.pop("main", None)


def _emb(seed):
    v = np.random.default_rng(seed).normal(size=512).astype("<f4")
    return base64.b64encode(v.tobytes()).decode()


def _device(c):
    adm = {"X-Admin-Token": "adm"}
    assert c.post("/v1/admin/sites", json={"id": "s", "name": "S", "timezone": "Asia/Kolkata"}, headers=adm).status_code == 200
    r = c.post("/v1/admin/devices", json={"site_id": "s", "name": "L1"}, headers=adm)
    return {"X-Device-Key": r.json()["device_key"]}


def test_health_and_auth(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/v1/ping").status_code == 401


def test_people_sync_and_stats(client):
    h = _device(client)
    assert client.get("/v1/ping", headers=h).json()["cloud_id"]
    ts = "2026-01-01T00:00:00Z"
    people = [{"id": f"p{i}", "name": f"P{i}", "embedding": _emb(i), "updated_at": ts, "created_at": ts} for i in range(3)]
    out = client.post("/v1/identities/batch", json={"identities": people}, headers=h).json()
    assert sorted(out["accepted"]) == ["p0", "p1", "p2"]
    assert client.get("/v1/stats", headers=h).json()["people"] == 3


def test_sightings_are_idempotent(client):
    h = _device(client)
    body = {"sightings": [{"id": "00000000-0000-4000-8000-000000000001", "person_id": "p0",
                           "seen_at": "2026-12-01T04:00:00Z"}]}
    for _ in range(2):
        assert client.post("/v1/sightings/batch", json=body, headers=h).status_code == 200
    assert client.get("/v1/stats", headers=h).json()["sightings"] == 1
