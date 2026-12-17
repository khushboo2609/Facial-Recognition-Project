
import logging
from contextlib import asynccontextmanager
from app.database import branch_count, initialize_database, visitor_count
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.services.attendance import (
    ATTENDANCE_MIN_SIMILARITY,
    export_attendance_csv,
    list_attendance,
    mark_from_result,
)

from app import settings
from app.services import gallery, liveness, spoof_log, sync
from app.services.recognition import (
    DEFAULT_THRESHOLD,
    check_registration_frame,
    load_recognition_resources,
    recognize_image,
    evaluate_lfw_image,
    compare_galleries_image,
)



from app.services.registration import (
    register_person_photos,
    list_registered,
    delete_person,
    get_remarks,
    update_details,
)


logger = logging.getLogger("facialiq")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the database and load recognition resources at startup."""
    initialize_database()
    load_recognition_resources()
    if liveness.REQUIRED:
        # Load (or download) the anti-spoofing models now, not on the first frame.
        liveness.antispoof.load()
    gallery.size()  # load the registered people into the vector index now
    sync.start_background()  # no-op unless a cloud is configured
    yield
    sync.stop_background()


app = FastAPI(
    title="ArcFace Facial Recognition API",
    summary="Face Registration, Recognition and Identity Management",
    description="""
# ArcFace Facial Recognition System

Welcome to the API documentation for the ArcFace face recognition project.

## Main Features
- Face recognition using ArcFace embeddings
- Face registration and identity management
- Face similarity matching
- Unknown-person detection
- Health monitoring

## How to use
1. Check the API health.
2. Register a person's face.
3. Upload an image for recognition.
4. View or delete registered identities.
""",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {
            "name": "System",
            "description": "API health checks and system information."
        },
        {
            "name": "Face Recognition",
            "description": "Upload images and identify faces using ArcFace."
        },
        {
            "name": "Identity Management",
            "description": "Register new people, list registered identities, and delete registrations."
        },
        {
            "name": "Sync",
            "description": "Offline-first sync with the cloud."
        },
        {
            "name": "Attendance",
            "description": "Daily first-seen and last-seen times for registered people, with CSV export."
        }
    ]
)

# Development setting for a separately running frontend.
# Restrict this to your frontend origin before deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"])
def root():
    return {
        "message": "ArcFace Face Recognition API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"])
def health():
    resources = load_recognition_resources()
    return {
        "status": "ok",
        "model": "buffalo_l",
        "provider": "CPUExecutionProvider",
        "gallery_size": resources["gallery_size"],
        "registered_count": gallery.size(),
        "home_branch": sync.computer_info()[0],
        "branch_people": branch_count(sync.computer_info()[0]) if sync.computer_info()[0] else None,
        "branch_capacity": settings.BRANCH_CAPACITY,
        "visitors": visitor_count(),
        "visitor_capacity": settings.VISITOR_CAPACITY,
        "indexed_vectors": gallery.vector_count(),
        "vector_index": gallery.index_kind(),
        "site_id": sync.settings.SITE_ID,
        "cloud_sync": sync.configured(),
        "detector_size": settings.DET_SIZE,
        "quality_check": settings.QUALITY_CHECK,
        "match_margin": settings.MATCH_MARGIN,
        "strict_antispoof": settings.STRICT_ANTISPOOF,
        "real_threshold": liveness.antispoof.REAL_THRESHOLD,
        "frames_required": liveness.FRAMES_REQUIRED,
        "liveness_required": liveness.REQUIRED,
        "antispoof_ready": liveness.antispoof.ready() if liveness.REQUIRED else None,
        "antispoof_error": liveness.antispoof.last_error() if liveness.REQUIRED else None,
    }


@app.post("/recognize", tags=["Face Recognition"])
async def recognize(
    file: UploadFile = File(...),
    threshold: float = Query(
        DEFAULT_THRESHOLD, ge=-1.0, le=1.0
    ),
):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Please upload an image file.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Basic upload-size protection: 10 MB.
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit.",
        )

    image_array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode the uploaded image.",
        )

    try:
        return recognize_image(image, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/register", tags=["Identity Management"])
async def register(
    name: str = Query(..., min_length=1, max_length=100),
    address: str = Query("", max_length=300),
    remarks: str = Query("", max_length=300, description="Greeting or remarks shown when the person is recognised."),
    files: list[UploadFile] = File(
        default=[],
        description=f"1 to {settings.MAX_PHOTOS} photos of the same person from different angles.",
    ),
    file: UploadFile | None = File(None, description="A single photo (same as sending one in `files`)."),
):
    uploads = list(files or [])
    if file is not None:
        uploads.insert(0, file)

    if not uploads:
        raise HTTPException(status_code=400, detail="Upload at least one photo.")

    if len(uploads) > settings.MAX_PHOTOS:
        raise HTTPException(
            status_code=400, detail=f"At most {settings.MAX_PHOTOS} photos can be used."
        )

    images = []
    for upload in uploads:
        if upload.content_type and not upload.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail="Upload image files only.")

        contents = await upload.read()

        if not contents:
            raise HTTPException(status_code=400, detail="An uploaded file is empty.")

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

        image = cv2.imdecode(
            np.frombuffer(contents, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image.")

        images.append(image)

    try:
        return register_person_photos(name, images, address, remarks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/register/check", tags=["Identity Management"])
async def register_check(file: UploadFile = File(...)):
    """Quick look at one picture before registering: one person, usable face?

    Answers status ok / no_face / multiple / poor_quality with a message. The
    Register page calls this while the camera runs to warn about extra people.
    """
    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image.")

    try:
        return check_registration_frame(image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/registered", tags=["Identity Management"])
def get_registered():
    return {"identities": list_registered()}


@app.patch("/registered/{person_id}", tags=["Identity Management"])
def edit_registered(
    person_id: str,
    address: str | None = Query(None, max_length=300),
    remarks: str | None = Query(None, max_length=300),
):
    """Change a person's address and/or remarks (greeting)."""
    try:
        return update_details(person_id, address, remarks)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/computer", tags=["Sync"])
def edit_computer(
    branch: str = Query("", max_length=200),
    address: str = Query("", max_length=300),
):
    """Set this computer's branch name and address (shown in the cloud)."""
    try:
        return sync.set_computer_info(branch, address)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/registered/{person_id}", tags=["Identity Management"])
def remove_registered(person_id: str):
    try:
        return delete_person(person_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/evaluate-lfw")
async def evaluate_lfw(
    file: UploadFile = File(...),
    threshold: float = Query(0.45, ge=-1.0, le=1.0),
):
    contents = await file.read()

    image = cv2.imdecode(
        np.frombuffer(contents, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        )

    try:
        return evaluate_lfw_image(image, threshold)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


@app.post("/compare-galleries", tags=["Face Recognition"])
async def compare_galleries(
    file: UploadFile = File(...),
    mode: str = Query("both", pattern="^(registered|lfw|both)$"),
    threshold: float = Query(DEFAULT_THRESHOLD, ge=0.0, le=1.0),
    check_liveness: bool = Query(
        False,
        description="Also judge whether the face is real or a photo/screen.",
    ),
    quality_check: bool = Query(
        False,
        description="Skip poor frames (too small, blurry, dark, turned) and say what to fix.",
    ),
    mark_attendance: bool = Query(
        False,
        description=(
            "Also record today's attendance when the best match is a "
            f"registered person scoring at least {ATTENDANCE_MIN_SIMILARITY}."
        ),
    ),
):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Please upload an image file.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit.",
        )

    image = cv2.imdecode(
        np.frombuffer(contents, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode the uploaded image.",
        )

    try:
        result = compare_galleries_image(
            image,
            threshold=threshold,
            mode=mode,
            enforce_quality=quality_check,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    # Anti-spoofing: is this a real face or a photo / phone screen?
    # Only a recognised, good-quality face needs it, so frames of strangers
    # and poor frames skip the two extra models (saves CPU time).
    if (
        liveness.REQUIRED
        and (check_liveness or mark_attendance)
        and result.get("bbox")
        and result.get("status") == "recognized"
    ):
        result["liveness"] = liveness.check_face(image, result["bbox"])
        if result["liveness"]["status"] == "spoof":
            try:
                spoof_log.log_attempt(result)
            except Exception:  # noqa: BLE001 - logging must never break recognition
                logger.exception("Could not log a spoof attempt")

    # The greeting is only shown for a face that passed the live check.
    if (
        result.get("status") == "recognized"
        and result.get("registered_id")
        and (result.get("liveness") or {}).get("status") != "spoof"
    ):
        details = get_remarks(result["registered_id"])
        result["remarks"] = details["remarks"]
        result["person_number"] = details["number"]

    if mark_attendance:
        # Attendance must never break recognition. If saving fails, the
        # recognition result is still returned and the error is reported.
        try:
            blocked = liveness.gate(result) if liveness.REQUIRED else None
            result["attendance"] = blocked or mark_from_result(result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not mark attendance")
            result["attendance"] = {
                "status": "error",
                "message": f"Attendance could not be saved: {exc}",
            }

    return result


@app.get("/spoof-attempts", tags=["Attendance"])
def get_spoof_attempts(limit: int = Query(100, ge=1, le=1000)):
    """Recent times a registered face was recognised but judged fake."""
    return spoof_log.list_attempts(limit)


@app.get("/sync/status", tags=["Sync"])
def sync_status():
    """Is this computer online, and how much is waiting to be uploaded."""
    return sync.get_status()


@app.get("/sync/cloud-stats", tags=["Sync"])
def sync_cloud_stats():
    """How many people and attendance records the cloud holds, versus this computer."""
    return sync.cloud_stats()


@app.get("/sync/cloud-attendance", tags=["Sync"])
def sync_cloud_attendance(day: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$")):
    """Attendance of the whole site for one day, merged from all computers (from the cloud)."""
    return sync.cloud_attendance(day)


@app.get("/sync/verify", tags=["Sync"])
def sync_verify():
    """Check, with evidence, that the cloud holds this computer's people and can identify them."""
    return sync.verify_cloud()


@app.post("/sync/now", tags=["Sync"])
def sync_now():
    """Run a sync round right now (waits for it to finish)."""
    return sync.sync_once()


_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


@app.get("/attendance", tags=["Attendance"])
def get_attendance(day: str | None = Query(None, pattern=_DATE_PATTERN)):
    """Who was present and who was absent on a day (default: today)."""
    try:
        return list_attendance(day)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/attendance/export", tags=["Attendance"])
def export_attendance(
    start: str | None = Query(None, pattern=_DATE_PATTERN),
    end: str | None = Query(None, pattern=_DATE_PATTERN),
):
    """Download attendance as a CSV file. No dates means every day."""
    try:
        content = export_attendance_csv(start, end)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if start and end and start == end:
        label = start
    else:
        label = f"{start or 'start'}_to_{end or 'latest'}"

    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="attendance_{label}.csv"'
        },
    )
