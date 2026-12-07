"""
POST /mark_attendance — single-image attendance (kept for backward
compatibility with the mobile app).

When the embedding cache is warm it skips the DB fetch and uses the
in-memory index instead, making this endpoint much faster.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.requests import Request

from api.deps import read_upload_image, student_response
from cache.embedding_cache import parse_face_encoding
from database import check_attendance_exists, fetch_registered_students, insert_attendance
from recognition.engine import decode_and_resize, detect_and_encode, find_best_match

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/mark_attendance")
async def mark_attendance(
    request: Request,
    db_name: str = Form(...),
    db_username: str = Form(""),
    db_password: str = Form(""),
    laravel_url: str = Form(""),
    file: UploadFile = File(...),
):
    """
    Mark attendance by matching a face against stored embeddings.

    - Detects the face in the uploaded image.
    - Compares its embedding against all registered candidates.
    - If a match above the threshold is found, inserts attendance
      (unless already marked today).
    """
    # 1. Read & decode
    image_bytes = await read_upload_image(file)

    try:
        image = decode_and_resize(image_bytes)
    except ValueError as exc:
        logger.warning("Image decode error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))

    # 2. Detect face(s) — allow multiple, use first
    try:
        _, embeddings = detect_and_encode(image, require_single_face=False)
    except ValueError as exc:
        logger.warning("Detection/encoding error: %s", exc)
        raise HTTPException(
            status_code=422,
            detail={"status": "error", "message": str(exc)},
        )

    if not embeddings:
        return {"status": "error", "message": "No face detected"}

    unknown_embedding = embeddings[0]

    # 3. Try the embedding cache first (fast path)
    emb_cache = getattr(request.app.state, "embedding_cache", None)
    best_match = None
    best_similarity = 0.0

    if emb_cache is not None:
        snapshot = emb_cache.get(db_name)
        if snapshot is not None and snapshot.size > 0:
            from recognition.matcher import Matcher
            from config import SIMILARITY_THRESHOLD

            matcher = Matcher(threshold=SIMILARITY_THRESHOLD)
            match = matcher.find_best(
                unknown_embedding, snapshot.similarity_index, snapshot.students,
            )
            if match is not None:
                best_match = match.student
                best_similarity = match.similarity

    # 4. Fallback: fetch from DB and linear scan
    if best_match is None:
        try:
            students = fetch_registered_students(
                db_name, db_username, db_password, laravel_url=laravel_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"status": "error", "message": str(exc)})
        except Exception as exc:
            logger.error("DB error fetching students: %s", exc)
            raise HTTPException(
                status_code=500,
                detail={"status": "error", "message": "Internal database error."},
            )

        if not students:
            return {"status": "failed", "message": "No registered faces found in this school."}

        stored: list = []
        for student in students:
            raw = student.get("face_encoding")
            if not raw:
                continue
            # Support both single-vector and multi-template encodings.
            for vec in parse_face_encoding(raw):
                stored.append((student, vec))

        result = find_best_match(unknown_embedding, stored)
        if result is not None:
            best_match, best_similarity = result

    if best_match is None:
        return {"status": "failed", "message": "Student Not Recognized"}

    cand_id = int(best_match["id"])
    student_name = best_match["cand_name"]
    student = student_response(best_match, similarity=round(best_similarity, 4))

    # 5. Fast duplicate guard: in-memory TTL cooldown
    att_cache = getattr(request.app.state, "attendance_cache", None)
    if att_cache is not None and not att_cache.can_mark(db_name, cand_id):
        return {
            "status": "failed",
            "student": student,
            "message": f"Attendance already processed for {student_name} — please wait",
        }

    # 6. Authoritative duplicate check (MySQL daily)
    try:
        already = check_attendance_exists(
            db_name, db_username, db_password, cand_id,
        )
    except Exception as exc:
        logger.error("DB error checking attendance: %s", exc)
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": "Internal database error."},
        )

    if already:
        if att_cache is not None:
            att_cache.mark(db_name, cand_id)
        return {
            "status": "failed",
            "student": student,
            "message": f"Attendance Already Marked for {student_name} Today",
        }

    # 7. Insert attendance
    try:
        outcome = insert_attendance(
            db_name, db_username, db_password, best_match, laravel_url=laravel_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"status": "error", "message": str(exc)})
    except Exception as exc:
        logger.error("DB error inserting attendance: %s", exc)
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": "Internal database error."},
        )

    if outcome == "already_marked":
        if att_cache is not None:
            att_cache.mark(db_name, cand_id)
        return {
            "status": "failed",
            "student": student,
            "message": f"Attendance Already Marked for {student_name} Today",
        }

    # Mark TTL cache on success
    if att_cache is not None:
        att_cache.mark(db_name, cand_id)

    logger.info(
        "Attendance marked: %s (id=%s, similarity=%.4f)",
        student_name, cand_id, best_similarity,
    )
    return {
        "status": "success",
        "student": student,
        "message": f"Attendance Marked for {student_name}",
    }
