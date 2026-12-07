"""
Configuration module for the Multi-Tenant Face Attendance System.

All tunable parameters are centralised here so they can be adjusted
without touching business logic.  Sensitive values are loaded from
environment variables via python-dotenv.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Database (remote MySQL host shared across all tenant schools)
# ---------------------------------------------------------------------------
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

# ---------------------------------------------------------------------------
# Storage & Attendance Mode ("mysql" | "local_api" | "laravel_api")
# ---------------------------------------------------------------------------
# - "mysql"       : Direct per-tenant MySQL for both face embeddings and attendance
# - "local_api"   : Local SQLite for face embeddings + Laravel REST API for attendance
# - "laravel_api" : Laravel REST APIs for face register, students fetch, and attendance
STORAGE_MODE = os.getenv("STORAGE_MODE", "laravel_api").strip().lower()
LOCAL_FACE_DB_PATH = os.getenv(
    "LOCAL_FACE_DB_PATH",
    os.path.join(os.path.dirname(__file__), "..", "face_store.db"),
)
LARAVEL_ATTENDANCE_URL = os.getenv(
    "LARAVEL_ATTENDANCE_URL",
    "https://live.capobrain.com/api/face-attendance/mark",
)
_default_register_url = (
    LARAVEL_ATTENDANCE_URL[:-5] + "/register"
    if LARAVEL_ATTENDANCE_URL.endswith("/mark")
    else "https://live.capobrain.com/api/face-attendance/register"
)
_default_students_url = (
    LARAVEL_ATTENDANCE_URL[:-5] + "/students"
    if LARAVEL_ATTENDANCE_URL.endswith("/mark")
    else "https://live.capobrain.com/api/face-attendance/students"
)
LARAVEL_REGISTER_URL = os.getenv("LARAVEL_REGISTER_URL", _default_register_url)
LARAVEL_STUDENTS_URL = os.getenv("LARAVEL_STUDENTS_URL", _default_students_url)
FACE_BACKEND_API_KEY = os.getenv("FACE_BACKEND_API_KEY", "")
APP_API_KEY = os.getenv("APP_API_KEY", "").strip()
ENABLE_SERVER_CAMERA = os.getenv("ENABLE_SERVER_CAMERA", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)

# ---------------------------------------------------------------------------
# Security & Production Hardening
# ---------------------------------------------------------------------------
ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
ENABLE_DOCS = os.getenv(
    "ENABLE_DOCS",
    "false" if ENVIRONMENT == "production" else "true",
).strip().lower() in ("1", "true", "yes")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))  # 10 MB per image
MAX_REGISTER_FILES = int(os.getenv("MAX_REGISTER_FILES", "12"))

# ---------------------------------------------------------------------------
# InsightFace model configuration
# ---------------------------------------------------------------------------
# "buffalo_sc" uses SCRFD detection + MobileFaceNet (w600k_mbf) recognition.
# 512-d embeddings, ~15 MB on disk, fast on CPU.
INSIGHTFACE_MODEL_NAME = "buffalo_sc"
INSIGHTFACE_MODEL_ROOT = os.path.join(os.path.dirname(__file__), "..", ".insightface_models")

# Allowed face-detection confidence (0.0 – 1.0).  Faces scored below this
# threshold are discarded as false positives.  SCRFD detector scores real
# faces at 0.7–0.95; setting this below 0.5 admits too many false detections.
DETECTION_THRESHOLD = 0.50

# ---------------------------------------------------------------------------
# Face-matching threshold (cosine similarity)
# ---------------------------------------------------------------------------
# InsightFace embeddings are L2-normalised, so dot-product equals cosine
# similarity.  Higher = more similar (range ≈ 0.0 – 1.0).
#
# Typical same-person scores:  0.60 – 0.95
# Typical impostor scores:     0.10 – 0.45
# Dangerous overlap zone:      0.40 – 0.60
#
#   0.65  — strict    (few false-positives; may miss in poor lighting)
#   0.55  — balanced  (recommended for attendance)
#   0.45  — lenient   (more false-positives)
SIMILARITY_THRESHOLD = 0.55

# ---------------------------------------------------------------------------
# Image pre-processing
# ---------------------------------------------------------------------------
MAX_IMAGE_WIDTH = 800

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "0")          # "0" = USB webcam, "rtsp://…", "http://…"
CAMERA_TARGET_FPS = int(os.getenv("CAMERA_TARGET_FPS", "30"))
CAMERA_FRAME_WIDTH = int(os.getenv("CAMERA_FRAME_WIDTH", "640"))
CAMERA_FRAME_HEIGHT = int(os.getenv("CAMERA_FRAME_HEIGHT", "480"))

# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------
FRAME_SKIP = int(os.getenv("FRAME_SKIP", "2"))             # Process every Nth frame
FRAME_PROCESS_WIDTH = int(os.getenv("FRAME_PROCESS_WIDTH", "640"))  # Resize before inference
DET_SIZE = (640, 640)                                       # InsightFace detection input size

# ---------------------------------------------------------------------------
# Camera reconnection
# ---------------------------------------------------------------------------
RECONNECT_BACKOFF_MIN = float(os.getenv("RECONNECT_BACKOFF_MIN", "1.0"))
RECONNECT_BACKOFF_MAX = float(os.getenv("RECONNECT_BACKOFF_MAX", "30.0"))
RECONNECT_READ_STREAK = int(os.getenv("RECONNECT_READ_STREAK", "50"))

# ---------------------------------------------------------------------------
# Attendance pipeline
# ---------------------------------------------------------------------------
ATTENDANCE_COOLDOWN_SECONDS = int(os.getenv("ATTENDANCE_COOLDOWN_SECONDS", "45"))
ATTENDANCE_QUEUE_MAX_SIZE = int(os.getenv("ATTENDANCE_QUEUE_MAX_SIZE", "256"))
ATTENDANCE_WORKERS = int(os.getenv("ATTENDANCE_WORKERS", "1"))
ATTENDANCE_MAX_RETRIES = int(os.getenv("ATTENDANCE_MAX_RETRIES", "3"))
ATTENDANCE_RETRY_BACKOFF = float(os.getenv("ATTENDANCE_RETRY_BACKOFF", "1.5"))
ATTENDANCE_DRAIN_TIMEOUT = float(os.getenv("ATTENDANCE_DRAIN_TIMEOUT", "5.0"))

# ---------------------------------------------------------------------------
# Live tracking / caches
# ---------------------------------------------------------------------------
LIVE_EVENT_MAXLEN = int(os.getenv("LIVE_EVENT_MAXLEN", "100"))

# ---------------------------------------------------------------------------
# Debug
# ---------------------------------------------------------------------------
DEBUG_SAVE_IMAGES = os.getenv("DEBUG_SAVE_IMAGES", "").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
