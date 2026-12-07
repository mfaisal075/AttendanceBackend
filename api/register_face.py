"""
POST /register_face — register (or update) a face for a candidate.

Supports both single-shot and multi-shot registration.  Multi-shot
captures frames from different angles and stores each as a separate
face template.  Live matching then compares the probe against every
template and keeps the best score — this handles side / tilted / partly
occluded faces far better than a single averaged vector.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.requests import Request

from api.deps import read_upload_limited
from config import MAX_REGISTER_FILES
from database import store_face_encoding
from recognition.engine import decode_and_resize, run_inference

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Quality thresholds for registration (stricter than live detection)
# ---------------------------------------------------------------------------
REG_MIN_FACE_SIZE = 80         # minimum bbox width/height in pixels
REG_MIN_DET_SCORE = 0.60       # minimum detection confidence

# Maximum face templates stored per candidate (one per image/angle).
MAX_FACE_TEMPLATES = 12
# Frames more similar than this to an already-kept template are treated
# as near-duplicates (same pose) and dropped to keep angular variety.
TEMPLATE_DEDUP_SIM = 0.95


def _extract_embedding(image_bytes: bytes, image_label: str = "image") -> np.ndarray:
    """
    Decode *image_bytes*, detect exactly one face, and return its
    512-d L2-normalised embedding.

    Raises ValueError with a human-readable message on failure.
    """
    try:
        image = decode_and_resize(image_bytes)
    except ValueError as exc:
        raise ValueError(f"{image_label}: decode failed — {exc}")

    faces = run_inference(image)
    if not faces:
        raise ValueError(f"{image_label}: no face detected")

    if len(faces) > 1:
        raise ValueError(
            f"{image_label}: {len(faces)} faces detected — "
            "please provide an image with exactly one face"
        )

    face = faces[0]
    det_score = float(face.get("det_score", 0))
    bbox = face.get("bbox")
    embedding = face.get("embedding")

    if embedding is None:
        raise ValueError(f"{image_label}: could not generate face embedding")

    # --- quality checks ---
    if det_score < REG_MIN_DET_SCORE:
        raise ValueError(
            f"{image_label}: face quality too low "
            f"(confidence {det_score:.2f}, need ≥ {REG_MIN_DET_SCORE:.2f}). "
            "Please ensure good lighting and a clear, frontal face."
        )

    if bbox is not None:
        _, _, w, h = bbox
        if w < REG_MIN_FACE_SIZE or h < REG_MIN_FACE_SIZE:
            raise ValueError(
                f"{image_label}: face too small in frame "
                f"({int(w)}×{int(h)} px, need ≥ {REG_MIN_FACE_SIZE} px). "
                "Please move closer to the camera."
            )

    return embedding.astype(np.float32)


def _dedupe_templates(
    embeddings: list[np.ndarray],
    max_templates: int = MAX_FACE_TEMPLATES,
    dup_threshold: float = TEMPLATE_DEDUP_SIM,
) -> list[np.ndarray]:
    """Drop near-identical frames, keeping at most *max_templates* angles.

    Frames more similar to an already-kept one than *dup_threshold* are
    treated as the same pose and discarded — this preserves angular
    coverage while removing redundant near-duplicate templates.
    """
    kept: list[np.ndarray] = []
    for emb in embeddings:
        if len(kept) >= max_templates:
            break
        if any(float(np.dot(emb, k)) > dup_threshold for k in kept):
            continue
        kept.append(emb)
    return kept


@router.post("/register_face")
async def register_face(
    request: Request,
    name: str = Form(...),
    db_name: str = Form(...),
    db_username: str = Form(""),
    db_password: str = Form(""),
    user_id: str = Form(...),
    laravel_url: str = Form(""),
    file: UploadFile | None = File(None),
    files: List[UploadFile] | None = File(None),
):
    """
    Register (or update) a face for a candidate.

    **Single-shot** (backward compatible)::

        POST /register_face
        file=<one image>

    **Multi-shot** (recommended — better accuracy)::

        POST /register_face
        files=<image1>  files=<image2>  files=<image3>  …  (3-5 images)

    When multiple images are provided the backend:
      1. Extracts a 512-d embedding from each image.
      2. Filters out low-quality frames (poor lighting, small face, blur).
      3. Stores EVERY remaining frame as a separate face template
         (front / side / different angles).  Matching compares the
         probe against all templates and keeps the best score.
    """
    # ---- collect image sources ----
    image_sources: list[tuple[str, bytes]] = []

    if file is not None:
        contents = await read_upload_limited(file, label=file.filename or "image")
        image_sources.append((file.filename or "single_shot", contents))

    if files is not None:
        if len(files) > MAX_REGISTER_FILES:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "error",
                    "message": f"Too many files uploaded (max {MAX_REGISTER_FILES}).",
                },
            )
        for i, f in enumerate(files):
            label = f.filename or f"shot_{i + 1}"
            contents = await read_upload_limited(f, label=label)
            image_sources.append((label, contents))

    if not image_sources:
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "message": "No image provided. Use 'file' or 'files'."},
        )

    # ---- extract embeddings from all frames ----
    embeddings: list[np.ndarray] = []
    failures: list[str] = []

    for label, img_bytes in image_sources:
        try:
            emb = _extract_embedding(img_bytes, label)
            embeddings.append(emb)
        except ValueError as exc:
            failures.append(str(exc))
            logger.warning("Registration: %s — skipped", exc)

    if not embeddings:
        # All frames failed — report why
        details = "; ".join(failures) if failures else "no valid face found"
        raise HTTPException(
            status_code=422,
            detail={
                "status": "error",
                "message": f"Registration failed — {details}",
            },
        )

    # ---- de-duplicate near-identical frames (keeps angular variety) ----
    templates = _dedupe_templates(embeddings)

    # ---- persist ----
    # Store every accepted angle as its own template; single shot keeps
    # the legacy flat-vector JSON form for backward compatibility.
    if len(templates) == 1:
        encoding_json = json.dumps(templates[0].tolist())
    else:
        encoding_json = json.dumps([t.tolist() for t in templates])

    # Pairwise similarity as a quality check (embeddings are now
    # L2-normalised in run_inference, so this is a true cosine in [0,1]).
    if len(templates) > 1:
        sims = []
        for i in range(len(templates)):
            for j in range(i + 1, len(templates)):
                sims.append(float(np.dot(templates[i], templates[j])))
        avg_sim = sum(sims) / len(sims) if sims else 0.0
        logger.info(
            "Multi-shot: %d/%d frames stored, avg pairwise similarity=%.4f",
            len(templates), len(image_sources), avg_sim,
        )
        if avg_sim < 0.55:
            logger.warning(
                "Multi-shot: low pairwise similarity (%.4f) — frames may "
                "contain different people or extreme pose/lighting variation.",
                avg_sim,
            )

    try:
        store_face_encoding(
            db_name,
            db_username,
            db_password,
            user_id,
            encoding_json,
            student_name=name,
            laravel_url=laravel_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"status": "error", "message": str(exc)})
    except Exception as exc:
        logger.error("DB error during registration: %s", exc)
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": "Internal database error. Please try again."},
        )

    # ---- invalidate cache ----
    emb_cache = request.app.state.embedding_cache
    if emb_cache is not None:
        emb_cache.invalidate(db_name)

    logger.info(
        "Face registered: user_id=%s, name=%s, db=%s (%d templates stored, %d skipped)",
        user_id, name, db_name, len(templates), len(failures),
    )

    return {
        "status": "success",
        "message": f"Face registered successfully for {name}",
        "templates_stored": len(templates),
        "frames_used": len(templates),
        "frames_total": len(image_sources),
        "frames_skipped": len(failures),
        "skipped_reasons": failures if failures else None,
    }


@router.get("/registered_students")
async def get_registered_students(
    db_name: str,
    db_username: str = "",
    db_password: str = "",
    laravel_url: str = "",
):
    """Return IDs and names of students with registered face embeddings for *db_name*."""
    from database import fetch_registered_students

    try:
        students = fetch_registered_students(
            db_name, db_username, db_password, laravel_url=laravel_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"status": "error", "message": str(exc)})
    except Exception as exc:
        logger.error("Error fetching registered students: %s", exc)
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": "Internal database error. Please try again."},
        )

    return {
        "status": "success",
        "count": len(students),
        "student_ids": [int(s["id"]) for s in students],
        "students": [
            {"id": int(s["id"]), "name": s.get("cand_name", "")}
            for s in students
        ],
    }
