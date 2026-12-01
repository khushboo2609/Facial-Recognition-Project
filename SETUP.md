# FacialIQ: run it on a new Windows computer

Works without internet after the first start, and without any cloud.

## You need (install once)
1. **Python 3.11** (3.10 or 3.12 also work): https://www.python.org/downloads/
   Tick **"Add python.exe to PATH"** in the installer.
2. **Node.js 20 LTS**: https://nodejs.org
3. **Git**: https://git-scm.com/download/win
4. If installing `insightface` fails with a "C++" / "build" error, install the
   **Microsoft C++ Build Tools**: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   (choose "Desktop development with C++"), then run the setup again.
5. Internet for the **first start only**: the face model (about 280 MB) and the
   anti-spoofing models are downloaded once.

## Steps
```
git clone <the repository address>
cd <the repository folder>
SETUP_WINDOWS.bat
```
`SETUP_WINDOWS.bat` creates the Python environment, installs everything, and
runs a check that tells you what is missing. When it says **READY**:

1. Double-click **START_BACKEND.bat** (wait until it says "Application startup complete").
   The first start downloads the models, so it can take a few minutes.
2. Double-click **START_FRONTEND.bat**.
3. Open **http://localhost:5173** in the browser and allow the camera.

Check the backend any time at http://127.0.0.1:8000/health

## If something fails
Run the check and send its output (or a screenshot) to the person who sent you this:
```
arcface_env\Scripts\activate
python tools\check_setup.py
```
Every `FAIL` line says what to install or fix.

## Notes
* **No cloud is needed.** Leave `facialiq.env` out, or copy `facialiq.env.example`
  to `facialiq.env` and edit it. Keep the cloud lines commented out to stay stand-alone.
* **The dataset gallery** (`embeddings\gallery_embeddings.npz`) is optional. Without it the
  app starts normally and only the "Dataset (LFW)" comparison is empty.
* **Registered people and attendance** are stored in the `storage` folder on this
  computer. It is created automatically and is not part of the repository.
* To use the exact package versions of the original computer, put its
  `requirements.lock.txt` next to `requirements.txt`; `SETUP_WINDOWS.bat` uses it first.
* Never upload `facialiq.env` or the `storage` folder to GitHub (the `.gitignore` already blocks them).
