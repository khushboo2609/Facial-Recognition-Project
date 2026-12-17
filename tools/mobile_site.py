"""Open FacialIQ on a phone or tablet over your Wi-Fi (HTTPS, so the camera is allowed).

What it does:
  1. starts the backend on this computer (only if it is not already running),
  2. builds the web page so it talks to "/api" on the same address,
  3. serves it over HTTPS on port 5173 and forwards /api to the backend,
  4. prints the address to type on the phone.

Run it with START_MOBILE.bat. Stop it with Ctrl+C (the backend it started stops too).
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
BACKEND_URL = "http://127.0.0.1:8000"
PORT = 5173


def lan_ips() -> list[str]:
    found: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; it only picks the Wi-Fi adapter
        found.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in found:
                found.append(ip)
    except OSError:
        pass
    return found


def backend_up() -> bool:
    try:
        with urllib.request.urlopen(f"{BACKEND_URL}/health", timeout=2):
            return True
    except Exception:
        return False


def npm_cmd() -> str:
    found = shutil.which("npm.cmd") or shutil.which("npm")
    if not found:
        sys.exit("npm was not found. Install Node.js from https://nodejs.org and run this again.")
    return found


def run(cmd: list[str], env: dict[str, str]) -> None:
    result = subprocess.run(cmd, cwd=FRONTEND, env=env)
    if result.returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}")


def main() -> None:
    if not FRONTEND.is_dir():
        sys.exit(f"Cannot find the frontend folder at {FRONTEND}")
    npm = npm_cmd()
    env = dict(os.environ, VITE_API_BASE_URL="/api", FACIALIQ_HTTPS="1", FACIALIQ_BACKEND=BACKEND_URL)

    if not (FRONTEND / "node_modules").is_dir():
        print("Installing web page packages, this takes a minute...")
        run([npm, "install"], env)
    if not (FRONTEND / "node_modules" / "@vitejs" / "plugin-basic-ssl").is_dir():
        print("Installing the HTTPS helper (once)...")
        run([npm, "install", "--no-save", "@vitejs/plugin-basic-ssl"], env)

    backend = None
    if backend_up():
        print("Backend already running on port 8000: using it.")
    else:
        print("Starting the backend (the first start loads the face model, wait a little)...")
        backend = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
            cwd=ROOT,
        )
        for _ in range(90):
            if backend_up():
                break
            if backend.poll() is not None:
                sys.exit("The backend stopped. Check facialiq.env and the backend window messages.")
            time.sleep(1)
        else:
            print("Backend is slow to start. The page will show 'API offline' until it is ready.")

    print("Building the web page for phones...")
    run([npm, "run", "build"], env)

    ips = lan_ips()
    print()
    print("=" * 66)
    print(" FacialIQ is ready for phones and tablets on THIS Wi-Fi network.")
    for ip in ips or ["<this-computer-ip>"]:
        print(f"   Phone / tablet address:  https://{ip}:{PORT}")
        print(f"   Kiosk (camera only):     https://{ip}:{PORT}/?kiosk=1")
    print(" The browser warns about the certificate the first time:")
    print("   choose Advanced, then Continue / Proceed. This is expected.")
    print(" Use only a Wi-Fi you trust. There is no login yet, so anyone on")
    print(" this Wi-Fi who opens the address can use the site. See MOBILE_SETUP.txt.")
    print(" Stop with Ctrl+C.")
    print("=" * 66)
    print()

    try:
        subprocess.run([npm, "run", "preview", "--", "--host", "0.0.0.0", "--port", str(PORT)], cwd=FRONTEND, env=env)
    except KeyboardInterrupt:
        pass
    finally:
        if backend is not None and backend.poll() is None:
            backend.terminate()


if __name__ == "__main__":
    main()
