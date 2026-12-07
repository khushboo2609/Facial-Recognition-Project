"""Live demo of the cloud medium: two branches on one machine, with test faces.

    python tools\\demo_two_branches.py

It starts a temporary cloud (the lite one) and two pretend computers, "JBM HQ"
and "Kandy", each with its own empty database, then shows step by step:
  1. people registered at JBM HQ reach the cloud,
  2. Kandy does NOT download them (each branch holds only its own people),
  3. a JBM HQ person walks into Kandy, is found through the cloud and is kept as a visitor,
  4. the visitor is recognised again with no cloud, and shows as a visitor in attendance,
  5. when Kandy's visitor folder is full the least recently seen visitor is removed,
  6. a branch at its limit refuses another registration.
The faces are made-up numbers (no camera, no photos), so it proves the cloud
logic, not the face model. Nothing of your real data is touched.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
CLOUD = next((p for p in (BACKEND.parent / "cloud_service_lite", BACKEND.parent.parent / "cloud_service_lite") if p.is_dir()), None)


# ------------------------------------------------------------ one pretend computer
def worker(command, args):
    import types

    import numpy as np

    sys.path.insert(0, str(BACKEND))
    fake = types.ModuleType("insightface")
    fake_app = types.ModuleType("insightface.app")

    class FaceAnalysis:  # the real face model is not needed for this demo
        def __init__(self, *a, **k): pass
        def prepare(self, *a, **k): pass

    fake_app.FaceAnalysis = FaceAnalysis
    fake.app = fake_app
    sys.modules.update({"insightface": fake, "insightface.app": fake_app})
    import app.database as db
    from app.services import attendance as att, gallery, registration as reg, sync

    db.initialize_database()

    def face(seed):
        v = np.random.default_rng(seed).normal(size=512)
        return (v / np.linalg.norm(v)).astype(np.float32)

    out = None
    if command == "place":
        out = sync.set_computer_info(args[0], args[1])
    elif command == "register":
        try:
            out = {"ok": reg.create_identity(args[0], face(int(args[1])), None, "", "")["name"]}
        except ValueError as exc:
            out = {"error": str(exc)}
    elif command == "sync":
        sync.sync_once()
        out = "synced"
    elif command == "people":
        out = [p["name"] for p in reg.list_registered()]
    elif command == "visitors":
        with db.get_connection() as c:
            out = [r[0].rsplit("_", 1)[0] for r in c.execute("SELECT person_id FROM visitors ORDER BY last_seen")]
    elif command == "see":      # a face appears in front of the camera
        sync.LOOKUP_GAP_SECONDS = 0
        v = face(int(args[0]))
        hits = gallery.search(v, 1)
        if hits and hits[0]["similarity"] >= 0.45:
            who, how = hits[0]["id"], "known on this computer"
        else:
            m = sync.identify_in_cloud(v, 0.45)
            who, how = (m["id"], "found through the cloud") if m else (None, "unknown")
        if who:
            r = att.log_sighting(who, similarity=0.95)
            out = {"how": how, "name": r["name"], "visitor": r["visitor"], "home": r["home_branch"]}
        else:
            out = {"how": how}
    elif command == "attendance":
        out = [{"name": p["name"], "visitor": p["visitor"], "home": p["home_branch"]}
               for p in att.list_attendance(args[0])["present"]]
    print(json.dumps(out))


# ------------------------------------------------------------------ the demo
def say(text, kind="step"):
    mark = {"step": "\n=== ", "ok": "  ✔ ", "info": "    "}[kind]
    print(mark + text)


def main():
    if CLOUD is None:
        sys.exit("Cannot find the cloud_service_lite folder next to this project.")
    tmp = Path(tempfile.mkdtemp())
    port = "8123"
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, CLOUD_DB=str(tmp / "cloud.db"), ADMIN_TOKEN="demo-token", BRANCH_CAPACITY="3")
    cloud = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", port, "--log-level", "warning"],
                             cwd=CLOUD, env=env)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(url + "/healthz", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            sys.exit("The demo cloud did not start.")

        def admin(path, body):
            req = urllib.request.Request(url + path, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "X-Admin-Token": "demo-token"})
            return json.loads(urllib.request.urlopen(req).read())

        admin("/v1/admin/sites", {"id": "DEMO", "name": "Demo company", "timezone": "Asia/Kolkata"})
        keys = {n: admin("/v1/admin/devices", {"site_id": "DEMO", "name": n})["device_key"] for n in ("HQ laptop", "Kandy laptop")}

        def run(machine, command, *args, cloud_url=url):
            e = dict(os.environ, FACIALIQ_DB_FILE=str(tmp / f"{machine}.db"), FACIALIQ_SITE_ID="DEMO",
                     FACIALIQ_SITE_TIMEZONE="Asia/Kolkata", FACIALIQ_CLOUD_URL=cloud_url,
                     FACIALIQ_DEVICE_KEY=keys[machine], FACIALIQ_BRANCH_CAPACITY="3", FACIALIQ_VISITOR_CAPACITY="2")
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", command, *map(str, args)],
                               capture_output=True, text=True, env=e)
            if r.returncode:
                sys.exit(r.stderr[-1500:])
            return json.loads(r.stdout.strip().splitlines()[-1])

        HQ, KD = "HQ laptop", "Kandy laptop"
        run(HQ, "place", "JBM HQ", "MG Road, New Delhi")
        run(KD, "place", "Kandy", "Temple Street, Kandy")
        today = time.strftime("%Y-%m-%d")

        say("1. People are registered at JBM HQ (limit for the demo: 3 per branch)")
        for seed, name in ((1, "Asha"), (2, "Bala"), (3, "Chitra")):
            run(HQ, "register", name, seed)
            say(f"{name} registered at JBM HQ", "info")
        run(HQ, "sync")
        stats = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/stats", headers={"X-Device-Key": keys[HQ]})).read())
        say(f"The cloud now holds {stats['people']} people: " + ", ".join(f"{b['name']} {b['people']}/{b['capacity']}" for b in stats["branches"]), "ok")

        say("2. A fourth person is refused: JBM HQ is full")
        say(run(HQ, "register", "Dev", 4).get("error", "NOT REFUSED"), "ok")

        say("3. Kandy has its own person and does not download JBM HQ's people")
        run(KD, "register", "Kumar", 11)
        run(KD, "sync")
        say("People stored on the Kandy computer: " + ", ".join(run(KD, "people")), "ok")

        say("4. Asha (a JBM HQ person) walks into Kandy")
        r = run(KD, "see", 1)
        say(f"{r['name']}: {r['how']}; visitor={r['visitor']}; home branch={r['home']}", "ok")
        say("Visitors kept at Kandy: " + ", ".join(run(KD, "visitors")), "info")
        say("A stranger nobody registered: " + run(KD, "see", 99)["how"], "ok")

        say("5. The cloud is switched off. Asha is recognised again from the visitor folder")
        r = run(KD, "see", 1, cloud_url="http://127.0.0.1:9")
        say(f"{r['name']}: {r['how']}; visitor={r['visitor']}", "ok")

        say("6. Kandy's visitor folder holds 2. Bala and Chitra arrive; the least recently seen visitor leaves")
        run(KD, "see", 2)
        run(KD, "see", 3)
        say("Visitors kept at Kandy now: " + ", ".join(run(KD, "visitors")) + "  (Asha was removed from this computer only)", "ok")
        say("Asha is still registered in the cloud and at JBM HQ: " + str("Asha" in " ".join(run(HQ, "people"))), "info")

        say("7. Attendance at Kandy today")
        run(KD, "sync")
        for p in run(KD, "attendance", today):
            say(f"{p['name']}" + (f"  [VISITOR from {p['home']}]" if p["visitor"] else ""), "info")

        say("8. What the cloud saw (its activity log)")
        req = urllib.request.Request(url + "/v1/admin/activity?site_id=DEMO&limit=40", headers={"X-Admin-Token": "demo-token"})
        for e in reversed(json.loads(urllib.request.urlopen(req).read())["events"]):
            say(f"{e['kind']:<12} {e['detail']}  ({e['computer']})", "info")
        print("\nDemo finished. Nothing of your real data was used or changed.")
    finally:
        cloud.terminate()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3:])
    else:
        main()
