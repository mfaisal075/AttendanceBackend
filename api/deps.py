"""
Shared FastAPI dependencies and error helpers.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import HTTPException, UploadFile
from starlette.requests import Request

from config import MAX_UPLOAD_BYTES


async def read_upload_limited(
    upload: UploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
    label: str = "uploaded file",
) -> bytes:
    """Read an uploaded file in chunks and reject if empty or larger than *max_bytes*."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024  # 256 KB
    try:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail={
                        "status": "error",
                        "message": f"{label} exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
                    },
                )
            chunks.append(chunk)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "message": f"Failed to read {label}."},
        )

    if total == 0:
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "message": f"Empty {label}."},
        )
    return b"".join(chunks)


read_upload_image = read_upload_limited


# ---------------------------------------------------------------------------
# Helper: build standardised student-detail dict from a DB row
# ---------------------------------------------------------------------------
def student_response(student: Dict[str, Any], **extra) -> Dict[str, Any]:
    """
    Return a consistent student detail payload from a candidate DB row.

    All endpoints use this builder so the mobile app always sees the
    same field names regardless of which API was called.
    """
    result: Dict[str, Any] = {
        "cand_id": int(student.get("id", 0)),
        "cand_name": student.get("cand_name", ""),
        "cand_user_id": student.get("cand_user_id", ""),
        "cand_bra_id": student.get("cand_bra_id", ""),
        "cand_school_id": student.get("cand_school_id", ""),
        "cand_class_id": student.get("cand_class_id", ""),
        "cand_section_id": student.get("cand_section_id", ""),
    }
    result.update(extra)
    return result


def error_response(status: str, message: str) -> dict:
    """Standardised error envelope: ``{"status": "...", "message": "..."}``."""
    return {"status": status, "message": message}


def raise_http(status_code: int, status: str, message: str) -> None:
    """Raise an HTTPException with a standardised dict ``detail``."""
    raise HTTPException(
        status_code=status_code,
        detail=error_response(status, message),
    )


def get_camera_manager(request: Request):
    """FastAPI dependency: return the global ``CameraManager`` singleton."""
    return request.app.state.camera_manager


def get_embedding_cache(request: Request):
    """FastAPI dependency: return the global ``EmbeddingCache`` singleton."""
    return request.app.state.embedding_cache


def get_attendance_cache(request: Request):
    """FastAPI dependency: return the global ``AttendanceCache`` singleton."""
    return request.app.state.attendance_cache


def get_attendance_queue(request: Request):
    """FastAPI dependency: return the global ``AttendanceQueue`` singleton."""
    return request.app.state.attendance_queue


def get_tracker(request: Request):
    """FastAPI dependency: return the global ``RecognitionTracker`` singleton."""
    return request.app.state.tracker
