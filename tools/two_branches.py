r"""Run a second branch next to your real one, for testing. Two modes.

MODE 1 - your real branch + ONE test branch (use this):
    python tools\two_branches.py --real-plus-b          (or double-click START_REAL_PLUS_B.bat)

    Your real branch keeps running the normal way (START_BACKEND.bat and START_FRONTEND.bat) with your real
    people and your real cloud. This starts only "Test Branch B":
        branch B backend    http://127.0.0.2:8002     website  http://127.0.0.2:5182
    Branch B has its own database and photos folder in  branch_tests\B  and connects to YOUR cloud, which must
    already be running (START_CLOUD.bat or Docker). People registered at Branch B are added to your cloud,
    so delete them from the Branch B website when you finish (see TEST_TWO_BRANCHES.txt).
    Needs the cloud's admin token once, to create a device key for Branch B:
        --admin-token TOKEN      (otherwise it asks)
    Settings are read from your facialiq.env; override with:
        --cloud-url URL   (default: FACIALIQ_CLOUD_URL, else http://127.0.0.1:8080)
        --site ID         (default: FACIALIQ_SITE_ID)

MODE 2 - two test branches A and B and a separate test cloud (nothing real is touched):
    python tools\two_branches.py                        (or double-click START_TWO_BRANCHES.bat)

Both modes:  --no-web   start only the backends, no websites
             --same-ip  use 127.0.0.1 for the test branches (different ports only)
To start again from nothing, close the windows and delete the folder branch_tests\.
"""
import getpass
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TESTS = PROJECT / "branch_tests"
CLOUD_PORT = 8090
TEST_ADMIN_TOKEN = "test-admin-token"      # only for the local test cloud of mode 2
TEST_SITE_ID = "TEST-SITE"
TIMEZONE = "Asia/Kolkata"
NO_WEB = "--no-web" in sys.argv
SAME_IP = "--same-ip" in sys.argv
REAL_PLUS_B = "--real-plus-b" in sys.argv


def option(name):
    if name in sys.argv:
        index = sys.argv.index(name)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return ""


def read_env_file():
    values = {}
    path = PROJECT / "facialiq.env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def b_address():
    return "127.0.0.1" if SAME_IP else "127.0.0.2"


if REAL_PLUS_B:
    BRANCHES = [{"key": "B", "name": "Test Branch B", "ip": b_address(), "api": 8002, "web": 5182}]
else:
    BRANCHES = [
        {"key": "A", "name": "Branch A", "ip": "127.0.0.1", "api": 8001, "web": 5181},
        {"key": "B", "name": "Branch B", "ip": b_address(), "api": 8002, "web": 5182},
    ]


def find_cloud_folder():
    for candidate in (PROJECT.parent / "cloud_service_lite", PROJECT / "cloud_service_lite"):
        if (candidate / "main.py").is_file():
            return candidate
    return None


def new_window_flags():
    return subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0


def wait_for(url, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(1)
    return False


def admin_call(base, token, path, body):
    request = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "X-Admin-Token": token})
    return json.loads(urllib.request.urlopen(request, timeout=20).read())


def ensure_devices(base, token, site_id, create_site, keys_file, label):
    """Create the site (test cloud only) and one device per test branch once; reuse the keys later."""
    keys = json.loads(keys_file.read_text()) if keys_file.is_file() else {}
    if create_site:
        try:
            admin_call(base, token, "/v1/admin/sites", {"id": site_id, "name": "Test company", "timezone": TIMEZONE})
        except urllib.error.HTTPError:
            pass  # the site already exists
    for branch in BRANCHES:
        if branch["key"] not in keys:
            try:
                result = admin_call(base, token, "/v1/admin/devices",
                                    {"site_id": site_id, "name": f"{label} {branch['name']}".strip()})
            except urllib.error.HTTPError as error:
                sys.exit(f"The cloud refused to create a device ({error.code}). Check the admin token and "
                         f"that the site '{site_id}' exists in that cloud.")
            keys[branch["key"]] = result["device_key"]
            keys_file.write_text(json.dumps(keys))
    return keys


def main():
    if not (PROJECT / "app" / "main.py").is_file():
        sys.exit("Run this from the project folder (the one that contains the app folder).")
    TESTS.mkdir(exist_ok=True)
    flags = new_window_flags()
    processes = []
    env_file = read_env_file()

    try:
        if REAL_PLUS_B:
            cloud_url = (option("--cloud-url") or env_file.get("FACIALIQ_CLOUD_URL") or "http://127.0.0.1:8080").rstrip("/")
            site_id = option("--site") or env_file.get("FACIALIQ_SITE_ID") or "default"
            timezone = env_file.get("FACIALIQ_SITE_TIMEZONE", "")
            if not wait_for(cloud_url + "/healthz", 8):
                sys.exit(f"Your cloud does not answer at {cloud_url}. Start it first "
                         "(START_CLOUD.bat in cloud_service_lite, or Docker), then run this again.")
            keys_file = TESTS / "keys_real.json"
            if not keys_file.is_file():
                token = option("--admin-token") or getpass.getpass("Admin token of your cloud (typing is hidden): ")
            else:
                token = ""
            keys = ensure_devices(cloud_url, token, site_id, False, keys_file, "")
            print(f"Your cloud answers at {cloud_url}; site {site_id}.")
            real_branch = env_file.get("FACIALIQ_BRANCH", "")
            if not real_branch:
                print("Note: your real computer has no branch name yet. Set it on its System & cloud page, "
                      "or the people of the real branch will not show a home branch.")
        else:
            cloud_dir = find_cloud_folder()
            if cloud_dir is None:
                sys.exit("Cannot find the cloud_service_lite folder next to this project.")
            (TESTS / "cloud").mkdir(exist_ok=True)
            cloud_url = f"http://127.0.0.1:{CLOUD_PORT}"
            site_id, timezone = TEST_SITE_ID, TIMEZONE
            cloud_env = dict(os.environ, CLOUD_DB=str(TESTS / "cloud" / "cloud.db"), ADMIN_TOKEN=TEST_ADMIN_TOKEN)
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(CLOUD_PORT),
                 "--log-level", "warning"], cwd=cloud_dir, env=cloud_env, creationflags=flags))
            if not wait_for(cloud_url + "/healthz"):
                sys.exit("The test cloud did not start.")
            keys = ensure_devices(cloud_url, TEST_ADMIN_TOKEN, site_id, True, TESTS / "keys.json", "Test")
            print(f"Test cloud is running on port {CLOUD_PORT}, site {site_id}.")

        # the backends, each with its own database, photos folder and key
        for branch in BRANCHES:
            folder = TESTS / branch["key"]
            folder.mkdir(exist_ok=True)
            env = dict(
                os.environ,
                FACIALIQ_DB_FILE=str(folder / "facialiq.db"),
                FACIALIQ_STORAGE_DIR=str(folder / "registered_faces"),
                FACIALIQ_SITE_ID=site_id,
                FACIALIQ_CLOUD_URL=cloud_url,
                FACIALIQ_DEVICE_KEY=keys[branch["key"]],
                FACIALIQ_BRANCH=branch["name"],
                FACIALIQ_COMPUTER_ADDRESS=f"{branch['ip']}:{branch['api']}",
                FACIALIQ_SYNC_INTERVAL="10",
            )
            if timezone:
                env["FACIALIQ_SITE_TIMEZONE"] = timezone
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", branch["ip"],
                 "--port", str(branch["api"])], cwd=PROJECT, env=env, creationflags=flags))

        # the websites, each pointing at its own backend
        npm = shutil.which("npm")
        if not NO_WEB:
            if npm is None:
                print("npm was not found, so the websites were not started (the backends are running).")
            else:
                for branch in BRANCHES:
                    env = dict(os.environ, VITE_API_BASE_URL=f"http://{branch['ip']}:{branch['api']}")
                    processes.append(subprocess.Popen(
                        [npm, "run", "dev", "--", "--host", branch["ip"], "--port", str(branch["web"]),
                         "--strictPort"], cwd=PROJECT / "frontend", env=env, creationflags=flags,
                        shell=(os.name == "nt")))

        ok = True
        for branch in BRANCHES:
            if wait_for(f"http://{branch['ip']}:{branch['api']}/health", 120):
                print(f"{branch['name']} backend is ready on {branch['ip']}:{branch['api']}")
            else:
                ok = False
                print(f"{branch['name']} backend did not answer. Look at its window for the error.")
        if not ok:
            sys.exit(1)

        print()
        for branch in BRANCHES:
            print(f"  {branch['name']}:  http://{branch['ip']}:{branch['web']}   (backend {branch['ip']}:{branch['api']})")
        if REAL_PLUS_B:
            print("  Your real branch: its normal address (usually http://localhost:5173)")
            print(f"  Cloud dashboard:  {cloud_url}/dashboard   (your own admin token)")
        else:
            print(f"  Cloud dashboard:  {cloud_url}/dashboard   admin token: {TEST_ADMIN_TOKEN}")
        print("\nSee TEST_TWO_BRANCHES.txt for the steps. Press Enter here to stop everything started by this window.")
        if not NO_WEB and npm:
            time.sleep(3)
            for branch in BRANCHES:
                webbrowser.open(f"http://{branch['ip']}:{branch['web']}")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
    finally:
        for process in processes:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
                else:
                    process.terminate()
        print("Stopped. Your test data stays in branch_tests\\ until you delete that folder.")


if __name__ == "__main__":
    main()
