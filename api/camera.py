"""
Camera control + live-feed API endpoints.

GET  /camera/start      — launch a camera session for a tenant
GET  /camera/stop       — stop one or all sessions
GET  /camera/status     — runtime statistics + tracker counters
GET  /camera/students   — students currently visible in the camera (Live Attendance cards)
GET  /attendance/live   — recent attendance outcomes
GET  /recognized/live   — recent recognition events
POST /camera/frame      — mobile app sends a frame for processing (Android-as-IP-camera)
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from starlette.requests import Request

from api.deps import (
    get_camera_manager,
    get_embedding_cache,
    get_tracker,
    student_response,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# GET /camera/start
# ---------------------------------------------------------------------------
@router.get("/camera/start")
async def camera_start(
    request: Request,
    source: str = Query("0", description="Camera spec: '0' for USB webcam, 'rtsp://…' for RTSP, 'http://…' for IP cam"),
    db_name: str = Query(..., description="Tenant database name"),
    db_username: str = Query(..., description="Tenant DB username"),
    db_password: str = Query(..., description="Tenant DB password"),
):
    """
    Start a live camera→recognition→attendance pipeline for *tenant*.

    The embeddings for this tenant are loaded into RAM on first start
    (and refreshed when ``POST /register_face`` is called).
    """
    from config import ENABLE_SERVER_CAMERA

    if not ENABLE_SERVER_CAMERA:
        raise HTTPException(
            status_code=403,
            detail={
                "status": "error",
                "message": "Server-side camera streaming is disabled.",
            },
        )

    mgr = get_camera_manager(request)
    try:
        session = mgr.start(
            source_raw=source,
            db_name=db_name,
            db_username=db_username,
            db_password=db_password,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"status": "error", "message": str(exc)})
    except Exception as exc:
        logger.exception("Failed to start camera session")
        raise HTTPException(status_code=500, detail={"status": "error", "message": "Failed to start camera session."})

    return {
        "status": "success",
        "session_id": session.session_id,
        "source": source,
        "tenant": db_name,
        "message": "Camera session started",
    }


# ---------------------------------------------------------------------------
# GET /camera/stop
# ---------------------------------------------------------------------------
@router.get("/camera/stop")
async def camera_stop(
    request: Request,
    session_id: str | None = Query(None, description="Session to stop; omit or use 'all' for every session"),
):
    """Stop one camera session or all sessions."""
    mgr = get_camera_manager(request)
    sid = None if session_id in (None, "all") else session_id
    count = mgr.stop(session_id=sid)
    return {
        "status": "success",
        "stopped_count": count,
        "message": f"Stopped {count} session(s)",
    }


# ---------------------------------------------------------------------------
# GET /camera/status
# ---------------------------------------------------------------------------
@router.get("/camera/status")
async def camera_status(
    request: Request,
    session_id: str | None = Query(None, description="Specific session; omit for all"),
):
    """Return runtime statistics for active camera session(s)."""
    mgr = get_camera_manager(request)
    return mgr.status(session_id=session_id)


# ---------------------------------------------------------------------------
# GET /attendance/live
# ---------------------------------------------------------------------------
@router.get("/attendance/live")
async def attendance_live(request: Request):
    """Return recent attendance-mark outcomes with full student details."""
    tracker = get_tracker(request)
    emb_cache = get_embedding_cache(request)
    events = tracker.recent_attendance()

    # Build a lookup of (tenant, cand_id) → student row
    student_map: dict[tuple, dict] = {}
    if emb_cache is not None:
        for e in events:
            key = (e.tenant, e.cand_id)
            if key in student_map:
                continue
            snapshot = emb_cache.get(e.tenant)
            if snapshot is not None:
                for s in snapshot.students:
                    if int(s.get("id", 0)) == e.cand_id:
                        student_map[key] = s
                        break

    return {
        "events": [
            {
                "ts": e.ts,
                "tenant": e.tenant,
                "student": student_response(
                    student_map.get((e.tenant, e.cand_id), {}),
                    cand_name=e.name,
                    cand_id=e.cand_id,
                    similarity=round(e.similarity, 4),
                    outcome=e.outcome,
                ),
            }
            for e in events
        ],
        "tracker": tracker.snapshot(),
    }


# ---------------------------------------------------------------------------
# GET /recognized/live
# ---------------------------------------------------------------------------
@router.get("/recognized/live")
async def recognized_live(request: Request):
    """Return recent per-frame recognition events with full student details."""
    tracker = get_tracker(request)
    emb_cache = get_embedding_cache(request)
    events = tracker.recent_events()

    # Build a lookup of (tenant, cand_id) → student row
    student_map: dict[tuple, dict] = {}
    if emb_cache is not None:
        for e in events:
            for r in e.recognized:
                key = (e.tenant, r.cand_id)
                if key in student_map:
                    continue
                snapshot = emb_cache.get(e.tenant)
                if snapshot is not None:
                    for s in snapshot.students:
                        if int(s.get("id", 0)) == r.cand_id:
                            student_map[key] = s
                            break

    return {
        "events": [
            {
                "ts": e.ts,
                "tenant": e.tenant,
                "source": e.source,
                "frame_seq": e.frame_seq,
                "faces_detected": e.faces_detected,
                "recognized": [
                    student_response(
                        student_map.get((e.tenant, r.cand_id), {}),
                        cand_name=r.name,
                        cand_id=r.cand_id,
                        similarity=round(r.similarity, 4),
                    )
                    for r in e.recognized
                ],
                "unknown_count": e.unknown_count,
                "inference_ms": round(e.inference_ms, 1),
            }
            for e in events
        ],
        "tracker": tracker.snapshot(),
    }


# ---------------------------------------------------------------------------
# GET /camera/students — students currently visible in the camera
# ---------------------------------------------------------------------------
@router.get("/camera/students")
async def camera_students(
    request: Request,
    session_id: str | None = Query(None, description="Filter by camera session; omit for all sessions"),
):
    """
    Return the students currently detected in the live camera feed.

    This endpoint powers the **student cards** section of the Live
    Attendance screen — each card shows the student's photo, name,
    class, section, and whether their attendance was just marked.

    The response merges the latest recognition event with full student
    details from the embedding cache.
    """
    tracker = get_tracker(request)
    emb_cache = get_embedding_cache(request)
    att_cache = getattr(request.app.state, "attendance_cache", None)
    mgr = get_camera_manager(request)

    # Determine which tenant(s) to query.
    # Two sources: active camera sessions AND recent tracker events
    # (the latter covers the POST /camera/frame mobile flow).
    tenants: list[str] = []

    if session_id:
        session = mgr.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail={"status": "error", "message": f"Session '{session_id}' not found"},
            )
        status_info = session.status()
        tenants = [status_info.get("tenant", "")]
    else:
        # From active camera sessions
        all_status = mgr.status()
        session_tenants = {
            s.get("tenant", "")
            for s in all_status.get("sessions", [])
            if s.get("running") and s.get("tenant")
        }
        # From recent tracker events (mobile frame flow)
        event_tenants = {
            e.tenant for e in tracker.recent_events()
            if e.tenant
        }
        tenants = list(session_tenants | event_tenants)

    if not tenants:
        return {
            "students": [],
            "last_frame_ts": None,
            "message": "No active camera sessions or recent frames",
        }

    # Get the latest recognition event(s) — one per tenant (newest first)
    all_events = tracker.recent_events()
    latest_by_tenant: dict[str, dict] = {}
    for e in reversed(all_events):
        if e.tenant in tenants and e.tenant not in latest_by_tenant:
            latest_by_tenant[e.tenant] = {
                "ts": e.ts,
                "tenant": e.tenant,
                "source": e.source,
                "frame_seq": e.frame_seq,
                "faces_detected": e.faces_detected,
                "recognized": [
                    {"name": r.name, "cand_id": r.cand_id, "similarity": round(r.similarity, 4)}
                    for r in e.recognized
                ],
                "unknown_count": e.unknown_count,
                "inference_ms": round(e.inference_ms, 1),
            }

    # Enrich recognized students with full details from the embedding cache
    students_cards: list[dict] = []
    seen = set()  # dedupe across tenants: (tenant, cand_id)

    for tenant, event in latest_by_tenant.items():
        snapshot = emb_cache.get(tenant) if emb_cache else None
        student_map: dict[int, dict] = {}
        if snapshot is not None:
            for s in snapshot.students:
                sid = int(s.get("id", 0))
                if sid:
                    student_map[sid] = s

        for rec in event["recognized"]:
            key = (tenant, rec["cand_id"])
            if key in seen:
                continue
            seen.add(key)

            full = student_map.get(rec["cand_id"], {})
            in_cooldown = (
                att_cache is not None
                and not att_cache.can_mark(tenant, rec["cand_id"])
            )

            students_cards.append(
                student_response(
                    full,
                    cand_name=rec["name"],
                    cand_id=rec["cand_id"],
                    similarity=rec["similarity"],
                    tenant=tenant,
                    attendance_marked=in_cooldown,
                    source=event["source"],
                )
            )

    # Determine the most recent frame timestamp
    last_ts = max(
        (e["ts"] for e in latest_by_tenant.values()),
        default=None,
    )

    return {
        "students": students_cards,
        "student_count": len(students_cards),
        "last_frame_ts": last_ts,
        "active_tenants": tenants,
    }


# ---------------------------------------------------------------------------
# POST /camera/frame  — mobile app sends individual frames for processing
# ---------------------------------------------------------------------------
@router.post("/camera/frame")
async def camera_frame(
    request: Request,
    db_name: str = Form(...),
    db_username: str = Form(""),
    db_password: str = Form(""),
    laravel_url: str = Form(""),
    file: UploadFile = File(...),
):
    """
    Process a single frame sent by the mobile app.

    Turns an Android phone into an IP camera: the app captures frames
    via its camera and POSTs them here.  The server runs detection +
    embedding-cache lookup + attendance marking using the same fast
    path as the live camera pipeline.

    Returns recognised students in this frame.  Attendance is enqueued
    to the background worker (non-blocking).
    """
    import time as _time

    # 1. Read & decode
    from api.deps import read_upload_image

    image_bytes = await read_upload_image(file)

    from recognition.engine import decode_and_resize, run_inference

    try:
        image = decode_and_resize(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"status": "error", "message": str(exc)})

    # 2. Detect all faces
    t0 = _time.perf_counter()
    try:
        faces = run_inference(image)
    except Exception as exc:
        logger.error("Frame inference error: %s", exc)
        raise HTTPException(status_code=500, detail={"status": "error", "message": "Face detection failed."})

    inference_ms = (_time.perf_counter() - t0) * 1000.0

    if not faces:
        return {
            "status": "success",
            "faces_detected": 0,
            "recognized": [],
            "inference_ms": round(inference_ms, 1),
        }

    # 3. Match against embedding cache (fast path — in-RAM)
    emb_cache = get_embedding_cache(request)
    snapshot = emb_cache.get(db_name) if emb_cache else None

    # Lazy-load if the cache is cold AND we have credentials (or API storage mode)
    from config import DB_USER, STORAGE_MODE
    has_creds = bool(STORAGE_MODE in ("local_api", "laravel_api") or DB_USER or db_username)
    if snapshot is None and emb_cache is not None and has_creds:
        try:
            snapshot = emb_cache.ensure_loaded(
                db_name, db_name, db_username, db_password, laravel_url=laravel_url,
            )
        except Exception as exc:
            logger.warning("Frame: could not load embedding cache: %s", exc)

    recognized: list[dict] = []
    unknown_count = 0
    att_cache = getattr(request.app.state, "attendance_cache", None)
    att_queue = getattr(request.app.state, "attendance_queue", None)
    tracker = get_tracker(request)

    if snapshot is not None and snapshot.size > 0:
        from config import SIMILARITY_THRESHOLD
        from recognition.matcher import Matcher

        matcher = Matcher(threshold=SIMILARITY_THRESHOLD)

        for face in faces:
            emb = face.get("embedding")
            det_score = face.get("det_score", 0)
            if emb is None:
                unknown_count += 1
                continue

            match = matcher.find_best(emb, snapshot.similarity_index, snapshot.students)
            if match is None:
                unknown_count += 1
                continue

            recognized.append(
                student_response(
                    match.student,
                    similarity=round(match.similarity, 4),
                    det_score=round(float(det_score), 3),
                )
            )

            # Enqueue attendance only if we have DB credentials
            if has_creds and att_cache is not None and att_queue is not None:
                if att_cache.can_mark(db_name, match.cand_id):
                    # Mark the TTL cache immediately to prevent duplicate
                    # enqueues from subsequent frames within the cooldown window.
                    att_cache.mark(db_name, match.cand_id)

                    from attendance.queue import AttendanceJob

                    enqueued = att_queue.put_nowait(
                        AttendanceJob(
                            tenant=db_name,
                            db_name=db_name,
                            db_username=db_username,
                            db_password=db_password,
                            student=match.student,
                            similarity=match.similarity,
                            detected_at=_time.monotonic(),
                            laravel_url=laravel_url,
                        )
                    )
                    if not enqueued:
                        # Queue full — unmark so the next frame can retry
                        att_cache.unmark(db_name, match.cand_id)
    else:
        unknown_count = len(faces)

    tracker.bump(
        frames_processed=1,
        faces_detected=len(faces),
        recognized=len(recognized),
        unknown=unknown_count,
    )
    if recognized:
        tracker.bump(attendance_enqueued=len(recognized))

    # Emit a RecognitionEvent so /recognized/live and /camera/students
    # can see mobile-frame results (same as the live camera pipeline).
    from recognition.tracker import RecognitionEvent, RecognizedStudent

    tracker.add_event(
        RecognitionEvent(
            ts=_time.monotonic(),
            tenant=db_name,
            source="mobile",
            frame_seq=0,  # mobile frames are stateless
            faces_detected=len(faces),
            recognized=[
                RecognizedStudent(
                    name=r["cand_name"], cand_id=r["cand_id"],
                    similarity=r["similarity"],
                )
                for r in recognized
            ],
            unknown_count=unknown_count,
            inference_ms=inference_ms,
        )
    )

    return {
        "status": "success",
        "faces_detected": len(faces),
        "recognized": recognized,
        "unknown_count": unknown_count,
        "inference_ms": round(inference_ms, 1),
        "message": (
            "Student Not Recognized"
            if len(faces) > 0 and not recognized
            else None
        ),
    }
