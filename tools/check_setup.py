"""Checks that this computer is ready to run FacialIQ and says what to fix.

Run from the project folder (the one that contains the `app` folder):

    python tools\\check_setup.py

It changes nothing. FAIL lines must be fixed; WARN and INFO lines are fine.
"""

import importlib
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
problems = 0


def line(kind, text, hint=""):
    global problems
    if kind == "FAIL":
        problems += 1
    print(f"[{kind:4}] {text}")
    if hint and kind in ("FAIL", "WARN"):
        print(f"       -> {hint}")


# ---- Python ---------------------------------------------------------------
v = sys.version_info
if v < (3, 9):
    line("FAIL", f"Python {v.major}.{v.minor} is too old.", "Install Python 3.10, 3.11 or 3.12.")
elif v >= (3, 13):
    line("WARN", f"Python {v.major}.{v.minor}: newer than the tested range.",
         "If installing packages fails, use Python 3.11 or 3.12.")
else:
    line("OK", f"Python {v.major}.{v.minor}")

in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
if not in_venv:
    line("WARN", "Not running inside a virtual environment.",
         r"Run  arcface_env\Scripts\activate  first (SETUP_WINDOWS.bat creates it).")

# ---- Python packages ------------------------------------------------------
packages = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("python_multipart", "python-multipart"),
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("insightface", "insightface"),
    ("onnxruntime", "onnxruntime"),
    ("faiss", "faiss-cpu"),
]
if sys.platform.startswith("win"):
    packages.append(("tzdata", "tzdata"))  # Windows has no time-zone database of its own
for module, pip_name in packages:
    try:
        mod = importlib.import_module(module)
        line("OK", f"{pip_name} {getattr(mod, '__version__', '')}".strip())
    except Exception as exc:  # noqa: BLE001
        hint = f"pip install {pip_name}"
        if module == "insightface":
            hint += ("   (on Windows this may need the Microsoft C++ Build Tools: "
                     "https://visualstudio.microsoft.com/visual-cpp-build-tools/ )")
        line("FAIL", f"{pip_name} is not usable ({type(exc).__name__}: {str(exc)[:80]})", hint)

try:
    import numpy as np

    if int(np.__version__.split(".")[0]) >= 2:
        line("INFO", "numpy 2.x in use. If insightface or onnxruntime errors appear, "
                     "install the versions that work on the original computer (requirements.lock.txt).")
except Exception:  # noqa: BLE001
    pass

# ---- project files --------------------------------------------------------
if (ROOT / "app" / "main.py").is_file():
    line("OK", "app\\main.py found")
else:
    line("FAIL", "app\\main.py not found.", "Run this from the project folder that contains the 'app' folder.")

gallery = ROOT / "embeddings" / "gallery_embeddings.npz"
if gallery.is_file():
    line("OK", f"Dataset gallery found ({gallery.stat().st_size // (1024 * 1024)} MB)")
else:
    line("WARN", "Dataset gallery (embeddings\\gallery_embeddings.npz) is missing.",
         "The app still starts; only the 'Dataset (LFW)' comparison is empty. "
         "Copy the file from the original computer if you need it.")

home_models = Path.home() / ".insightface" / "models" / "buffalo_l"
if home_models.is_dir():
    line("OK", "Face model (buffalo_l) already downloaded")
else:
    line("INFO", "Face model (buffalo_l, about 280 MB) will be downloaded on the first start. Internet needed once.")

spoof = list((ROOT / "models" / "anti_spoof").glob("*.onnx")) if (ROOT / "models" / "anti_spoof").is_dir() else []
if len(spoof) >= 2:
    line("OK", "Anti-spoofing models present")
else:
    line("INFO", "Anti-spoofing models will be downloaded from GitHub on the first start. Internet needed once.")

env_file = ROOT / "facialiq.env"
line("OK" if env_file.is_file() else "INFO",
     "facialiq.env found (settings of this computer)" if env_file.is_file()
     else "No facialiq.env: running stand-alone with default settings (fine).")

# ---- folders and port -----------------------------------------------------
try:
    test_dir = ROOT / "storage"
    test_dir.mkdir(exist_ok=True)
    probe = test_dir / ".write_test"
    probe.write_text("x")
    probe.unlink()
    line("OK", "storage folder is writable")
except Exception as exc:  # noqa: BLE001
    line("FAIL", f"Cannot write to the storage folder ({exc}).", "Move the project to a normal folder such as C:\\FacialIQ.")

sock = socket.socket()
try:
    sock.bind(("127.0.0.1", 8000))
    line("OK", "Port 8000 is free")
except OSError:
    line("WARN", "Port 8000 is already in use.", "Close the other FacialIQ backend window, or it is already running.")
finally:
    sock.close()

# ---- frontend -------------------------------------------------------------
node = shutil.which("node")
npm = shutil.which("npm")
if not node or not npm:
    line("FAIL", "Node.js / npm not found (needed for the web page).", "Install Node.js 20 LTS from https://nodejs.org")
else:
    try:
        ver = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        major = int(ver.lstrip("v").split(".")[0])
        line("OK" if major >= 18 else "FAIL", f"Node.js {ver}",
             "" if major >= 18 else "Install Node.js 20 LTS.")
    except Exception:  # noqa: BLE001
        line("WARN", "Could not read the Node.js version.")

frontend = ROOT / "frontend"
if not (frontend / "package.json").is_file():
    line("FAIL", "frontend\\package.json not found.", "The frontend folder is missing from this copy.")
elif not (frontend / "node_modules").is_dir():
    line("WARN", "Frontend packages not installed yet.", "cd frontend  then  npm install")
else:
    line("OK", "Frontend packages installed")

print()
if problems:
    print(f"{problems} problem(s) to fix (the FAIL lines above). Then run this check again.")
    sys.exit(1)
print("READY. Start the backend (START_BACKEND.bat) and the web page (START_FRONTEND.bat).")
