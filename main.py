from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from config import (
    APP_API_KEY,
    ATTENDANCE_COOLDOWN_SECONDS,
    ATTENDANCE_DRAIN_TIMEOUT,
    ATTENDANCE_MAX_RETRIES,
    ATTENDANCE_QUEUE_MAX_SIZE,
    ATTENDANCE_RETRY_BACKOFF,
    ATTENDANCE_WORKERS,
    ENABLE_DOCS,
    LOG_LEVEL,
    SIMILARITY_THRESHOLD,
)
from recognition.engine import get_face_app

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

def _build_singletons():
    """Create and wire all pipeline singletons.  Called during lifespan startup."""
    from attendance.cache import AttendanceCache
    from attendance.queue import AttendanceQueue
    from attendance.worker import AttendanceWorker
    from cache.embedding_cache import EmbeddingCache
    from camera.manager import CameraManager
    from database import fetch_registered_students
    from recognition.matcher import Matcher
    from recognition.tracker import RecognitionTracker

    tracker = RecognitionTracker(maxlen=100)
    emb_cache = EmbeddingCache(db_fetcher=fetch_registered_students)
    att_cache = AttendanceCache(ttl_seconds=ATTENDANCE_COOLDOWN_SECONDS)
    att_queue = AttendanceQueue(maxsize=ATTENDANCE_QUEUE_MAX_SIZE)
    matcher = Matcher(threshold=SIMILARITY_THRESHOLD)
    worker = AttendanceWorker(
        queue=att_queue,
        attendance_cache=att_cache,
        tracker=tracker,
        worker_count=ATTENDANCE_WORKERS,
        max_retries=ATTENDANCE_MAX_RETRIES,
        retry_backoff=ATTENDANCE_RETRY_BACKOFF,
    )
    cam_mgr = CameraManager(
        embedding_cache=emb_cache,
        attendance_cache=att_cache,
        attendance_queue=att_queue,
        matcher=matcher,
        tracker=tracker,
    )

    return {
        "tracker": tracker,
        "embedding_cache": emb_cache,
        "attendance_cache": att_cache,
        "attendance_queue": att_queue,
        "matcher": matcher,
        "attendance_worker": worker,
        "camera_manager": cam_mgr,
    }


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    logger.info("Warming up InsightFace engine …")
    get_face_app()
    logger.info("InsightFace engine is ready.")

    ctx = _build_singletons()
    app.state.embedding_cache = ctx["embedding_cache"]
    app.state.attendance_cache = ctx["attendance_cache"]
    app.state.attendance_queue = ctx["attendance_queue"]
    app.state.camera_manager = ctx["camera_manager"]
    app.state.tracker = ctx["tracker"]

    ctx["attendance_worker"].start()
    logger.info("Attendance worker(s) started.")

    if not APP_API_KEY:
        logger.warning(
            "APP_API_KEY is not set — API endpoints are unauthenticated! "
            "Set APP_API_KEY in .env before deploying to production."
        )
    else:
        logger.info("APP_API_KEY authentication enabled.")

    yield  # ← application runs here

    # --- Shutdown ---
    logger.info("Shutting down camera sessions …")
    ctx["camera_manager"].stop_all()

    logger.info("Draining attendance queue …")
    ctx["attendance_worker"].stop(drain_timeout=ATTENDANCE_DRAIN_TIMEOUT)

    # Close all DB connection pools
    from database.repository import close_all_pools  # noqa: E402
    close_all_pools()

    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Multi-Tenant Face Attendance System",
    description="InsightFace-powered real-time multi-person facial recognition for school attendance.",
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

# --- Validation error handler ---
# Converts FastAPI's default 422 detail (list of field errors) into our
# standardised {"status":"error","message":"..."} envelope so the mobile
# app can display a human-readable reason.
from fastapi.exceptions import RequestValidationError                  # noqa: E402
from fastapi.responses import JSONResponse                            # noqa: E402


# --- App API Key authentication middleware ---
_PUBLIC_PATHS = {"/"}


@app.middleware("http")
async def verify_app_api_key(request, call_next):
    """Require X-APP-KEY (or Authorization: Bearer <key>) when APP_API_KEY is set."""
    if APP_API_KEY and request.url.path not in _PUBLIC_PATHS:
        provided = request.headers.get("x-app-key", "").strip()
        if not provided:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        if not provided or not hmac.compare_digest(provided, APP_API_KEY):
            return JSONResponse(
                status_code=401,
                content={"status": "error", "message": "Unauthorized"},
            )
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    field_errors = exc.errors()
    missing = []
    for err in field_errors:
        loc = " → ".join(str(p) for p in err.get("loc", []))
        missing.append(f"{loc}: {err.get('msg', 'invalid')}")
    message = "Missing or invalid fields: " + "; ".join(missing)
    logger.warning("Validation error: %s", message)
    return JSONResponse(
        status_code=422,
        content={"status": "error", "message": message},
    )

# --- Mount routers ---
from api.register_face import router as register_router       # noqa: E402
from api.mark_attendance import router as attendance_router   # noqa: E402
from api.camera import router as camera_router                # noqa: E402

app.include_router(register_router)
app.include_router(attendance_router)
app.include_router(camera_router)


@app.get("/")
def home():
    """Health-check / welcome endpoint."""
    return {"message": "Multi-Tenant System Online — InsightFace Engine v3"}
