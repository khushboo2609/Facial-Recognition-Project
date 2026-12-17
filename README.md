# FacialIQ

A local face-recognition web app built on **ArcFace** (InsightFace `buffalo_l`).
Upload a photo or use your webcam to recognise people against your own registered
identities and a public dataset, and record daily attendance with first-seen and
last-seen times.

> **Status:** academic / prototype project. It runs on one computer per branch, has no
> user login, and is **not** hardened for public or production use. Read
> [Privacy and responsible use](#privacy-and-responsible-use) before using it with
> real people.

## Features

- **Face recognition** from an uploaded image, with similarity score, detection
  score and the top 5 closest matches.
- **Choose what to compare against:** registered people, the LFW dataset gallery,
  or both.
- **Register people** with a name and up to five photos (uploaded, or five guided webcam
  photos), list them, and remove them. Registration checks the picture while you register:
  it warns about **more than one person**, a dark, bright, blurry, small or turned face,
  and refuses a face that already looks registered.
- **Live camera:** webcam recognition with a face box and name drawn over the video, a
  warning when several people are in view (only the closest is identified), and an
  anti-spoofing check against photos held up to the camera.
- **Branches and cloud (optional):** several branches can work offline and sync through a
  small cloud service, so a person registered at one branch is recognised as a **visitor**
  at another. Photos never leave the branch.
- **Phone and tablet:** the same website works in a phone or tablet browser, with a
  camera-only **kiosk mode** and an installable home-screen app (see
  [Phone and tablet](#phone-and-tablet)).
- **Attendance:** the first and last time each registered person was seen each day,
  a present/absent list, and CSV export.
- **Adjustable threshold** for how strict a match must be.
- **API docs** generated automatically (Swagger and ReDoc).

## How it works

```mermaid
flowchart LR
  A[Browser<br/>React + Vite] -->|image or webcam frame| B[FastAPI backend]
  B --> C[InsightFace buffalo_l<br/>detect face, 512-number embedding]
  C --> D{Cosine similarity<br/>vs threshold}
  D --> E[(Registered people<br/>SQLite + embeddings)]
  D --> F[(Dataset gallery<br/>LFW .npz)]
  B --> G[(Attendance<br/>SQLite)]
```

1. The backend finds faces in the image and keeps the **largest** (closest) one.
2. The face becomes a 512-number embedding, normalised to length 1.
3. It is compared with every stored embedding using cosine similarity.
4. If the best score is at or above the threshold (default **0.45**) the person is
   recognised, otherwise the result is `unknown`.
5. For attendance, only a **registered** person with similarity **0.50 or higher**
   is marked present.

## Branches, cloud and visitors

Every branch is a complete system (website, backend, SQLite and photos) and keeps working
without the internet. An optional cloud service links branches: `cloud_service/` (Docker,
FastAPI, PostgreSQL with pgvector) or `cloud_service_lite/` (no Docker, SQLite). Branches
sync with device keys and send only embeddings, names, remarks and attendance.

- A person has one **home branch**. At another branch they are shown as a **visitor**, and
  the home branch's attendance later lists the visit and where it happened.
- To try this on one computer, `tools/two_branches.py` starts a second branch with its own
  database and photos folder (`FACIALIQ_DB_FILE`, `FACIALIQ_STORAGE_DIR`). See
  `TEST_TWO_BRANCHES.txt`, `START_TWO_BRANCHES.bat` and `START_REAL_PLUS_B.bat`.
- Never commit device keys, admin tokens or test data (`branch_tests/`).

## Tech stack

| Layer | Tools |
| --- | --- |
| Backend | Python 3.10, FastAPI, Uvicorn |
| Recognition | InsightFace (`buffalo_l`), ONNX Runtime (CPU), OpenCV, NumPy |
| Storage | SQLite, NumPy `.npy` / `.npz` files |
| Frontend | React 19, Vite 8 |

## Project structure

```
app/
  main.py                  API routes, upload checks, CORS
  database.py              SQLite connection and tables
  settings.py              Settings, read from facialiq.env
  services/
    recognition.py         Model loading, matching, picture-quality checks
    registration.py        Register, list, delete people
    attendance.py          Daily first/last seen, CSV export
    sync.py                Branch to cloud sync and visitor lookup
    antispoof.py, liveness.py   Real-face checks
cloud_service/             Cloud with Docker + PostgreSQL/pgvector
cloud_service_lite/        Cloud without Docker (SQLite)
tools/                     two_branches.py, mobile_site.py, calibrate.py, check_setup.py
frontend/                  React web app
  src/App.jsx              All pages
  public/                  Home-screen app files (manifest, service worker, icons)
START_MOBILE.bat           Serve the site over HTTPS for phones and tablets
MOBILE_SETUP.txt           Phone and tablet setup steps
src/                       Dataset preparation and evaluation scripts
embeddings/                Dataset gallery (gallery_embeddings.npz)
results/                   Evaluation tables
START_REDOC.bat            Windows shortcut: start API and open ReDoc
requirements.txt           Python packages
```

Not stored in the repository: `storage/` (registered faces and the database),
`dataset/` (LFW images), and virtual environments. See `.gitignore`.

## Requirements

- Python **3.10**
- Node.js **20.19+** or **22.12+**
- A webcam, for the Live camera page (optional)
- About 2 GB free disk space for packages and the model download

Developed and tested on Windows. The backend and frontend are cross-platform;
`START_REDOC.bat` is Windows only.

## Setup

### 1. Backend

```powershell
python -m venv arcface_env
.\arcface_env\Scripts\Activate.ps1        # macOS/Linux: source arcface_env/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

The API runs at `http://127.0.0.1:8000` (docs at `/docs` and `/redoc`).

On first start InsightFace downloads the `buffalo_l` model (a few hundred MB) into
`~/.insightface`. The backend also needs `embeddings/gallery_embeddings.npz`; it
will not start without it (see [Dataset gallery](#dataset-gallery)).

### 2. Frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the address Vite prints, usually `http://localhost:5173`.
To point the page at a different backend, copy `frontend/.env.example` to
`frontend/.env` and set `VITE_API_BASE_URL`.

## Phone and tablet

The website adapts to small screens (menu at the bottom, larger buttons) and can be added
to the home screen. The phone only shows the page and sends camera pictures; the face model
keeps running on the computer, which must stay on and be on the same Wi-Fi.

1. Run `START_MOBILE.bat` (Windows). It starts the backend if needed, builds the page and
   serves it over **HTTPS** on port 5173, forwarding `/api` to the backend. Phones only
   allow the camera on HTTPS pages.
2. Allow port 5173 through the Windows firewall once (command in `MOBILE_SETUP.txt`).
3. On the phone, open the `https://<computer-ip>:5173` address it prints and accept the
   certificate warning (the certificate is self-made).
4. Open **Live camera**. For a tablet at a door, press **Kiosk mode** or open
   `https://<computer-ip>:5173/?kiosk=1`: camera only, full screen, screen kept awake.

Do not run `START_MOBILE.bat` and `npm run dev` at the same time (both use port 5173).
The phone connects to the main branch (port 8000) only.

> **Security:** there is no login. While the phone site runs, anyone on the same Wi-Fi who
> opens the address can use the whole site, including Register and Remove. Use only a Wi-Fi
> you trust and never forward port 5173 to the internet. It was tested in a desktop browser
> pretending to be a phone, not yet on real phones.

## Using the app

| Page | What it does |
| --- | --- |
| Overview | API status, counts, latest results |
| Face recognition | Upload an image, pick the gallery (registered / dataset / both), set the threshold |
| Live camera | Webcam recognition; tick **Mark attendance** to record registered people |
| Attendance | Pick a date: who was present (first/last seen, visits) and who was absent; download CSV |
| Register a person | Add a name and up to five photos, or use the guided webcam (5 photos) |
| Registered people | List and remove identities |
| Recent activity | Recognition results from this browser session |

### Attendance rules

- Only registered people can mark attendance. Dataset matches and unknown faces are ignored.
- The similarity must be at least **0.50**.
- The first sighting of the day sets **first seen**; every later sighting updates **last seen**.
- Being seen again after **5 minutes** or more counts as a new visit.
- One row per person per day, stored in the SQLite `attendance` table.
- Times use the local time of the computer running the backend.

Settings are at the top of `app/services/attendance.py`
(`ATTENDANCE_MIN_SIMILARITY`, `VISIT_GAP_SECONDS`). The webcam checks one frame about
every 1.5 seconds (`LIVE_INTERVAL_MS` in `frontend/src/App.jsx`).

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Status, model name, dataset gallery size |
| `POST /recognize` | Match a photo against registered people only |
| `POST /compare-galleries` | Match against `registered`, `lfw` or `both`; returns the top 5. Add `mark_attendance=true` to record attendance |
| `POST /evaluate-lfw` | Match against the dataset gallery only (testing) |
| `POST /register?name=...` | Register a person from one or more photos |
| `POST /register/check` | Check one picture before registering: `ok`, `no_face`, `multiple` or `poor_quality`, with a message |
| `GET /registered` | List registered people |
| `DELETE /registered/{id}` | Remove a person |
| `GET /attendance?day=YYYY-MM-DD` | Present and absent lists for a day (default today) |
| `GET /attendance/export?start=&end=` | CSV download; no dates means all days |

Uploads must be images under 10 MB. Full interactive documentation is at `/docs`.

## Dataset gallery

The dataset gallery is built from [Labeled Faces in the Wild (LFW)](https://vis-www.cs.umass.edu/lfw/).
The images are **not** included in this repository; download them from the official
site. The scripts in `src/` prepare the splits, build the gallery embeddings and
evaluate recognition (for example `prepare_lfw.py`, `create_lfw_recognition_split.py`,
`create_gallery_embeddings.py`, `build_clean_gallery.py` and the `evaluate_*.py`
scripts). Evaluation tables are saved in `results/`.

## Privacy and responsible use

Face images and embeddings are **biometric personal data**.

- Everything stays on your computer. Nothing is sent to a third party.
- Registered photos, embeddings and attendance records are stored **unencrypted** in `storage/`.
  This folder is excluded from Git. **Never publish it.**
- Only register and recognise people who have **agreed**, and tell them attendance is recorded.
- There is **no authentication**, and CORS allows all origins (development setting).
  Do not expose the API to the internet.
- Recognition can be wrong. An anti-spoofing check reduces the chance that a photo held up
  to the camera is accepted, but it is not proof. Do not use it for security or for
  decisions about people.
- The phone site has **no login** and uses a self-made HTTPS certificate (see
  [Phone and tablet](#phone-and-tablet)). There is no written consent record yet.

## Limitations

- Only the largest (closest) face in each image is identified; a group gets a warning.
- Tested at demo scale and with a stand-in face model in automated tests; accuracy has not
  been measured on a large set of real people.
- The phone and tablet version has not been tested on real devices yet.
- The default threshold (0.45) is an exploratory value and has not been fully calibrated.
- Recognition runs on the CPU, at roughly half a second per image.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Backend fails with a gallery error | `embeddings/gallery_embeddings.npz` is missing |
| Page says "Cannot connect to the backend" | Backend is not running on port 8000, or it hit an error: read the backend terminal |
| `npm run dev` fails with a native binding error | Delete `frontend/node_modules` and `frontend/package-lock.json`, then run `npm install` again |
| `ENOSPC` / no space left | Free disk space (npm and pip use the system drive for caches) |
| Camera does not start | Allow camera access in the browser; it only works on `localhost` or HTTPS. On a phone use `START_MOBILE.bat` and its `https://` address |
| Phone cannot open the address | Same Wi-Fi? Firewall rule for port 5173 added? Network set to "Private" in Windows? See `MOBILE_SETUP.txt` |
| Registration says "More than one person" | Only one person may be in front of the camera while registering |
| Dataset photo is "unknown" | Check the threshold and that the person is in the gallery; read the top-matches table |

## Roadmap

- Separate check-in and check-out events
- A login or PIN, trusted HTTPS and a written consent record
- Measure accuracy on real people; calibrated thresholds
- Multi-face recognition and IP camera (RTSP) input
- Point the phone site at another branch (for visitor demos)

## Acknowledgements

- [InsightFace](https://github.com/deepinsight/insightface) for the ArcFace models.
  Check InsightFace's license terms: its pretrained models are provided for
  **non-commercial research** use.
- [Labeled Faces in the Wild](https://vis-www.cs.umass.edu/lfw/) dataset.
- [FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/) and [Vite](https://vite.dev/).

## License

The code in this repository is released under the [MIT License](LICENSE).
The InsightFace models and the LFW dataset have their own licenses.

## Author

Khushboo Kumari
