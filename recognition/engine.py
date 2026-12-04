"""
Face recognition engine powered by InsightFace.

Contains the singleton FaceAnalysis model, image decoding helpers,
and thread-safe inference.  All callers (HTTP endpoints and camera
pipeline threads) route through the model lock so that concurrent
ONNX sessions do not race.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis  # type: ignore

from config import (
    DEBUG_SAVE_IMAGES,
    DETECTION_THRESHOLD,
    INSIGHTFACE_MODEL_NAME,
    INSIGHTFACE_MODEL_ROOT,
    MAX_IMAGE_WIDTH,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton model + thread-safety lock
# ---------------------------------------------------------------------------
_face_app: Optional[FaceAnalysis] = None
_model_lock = threading.RLock()  # serialises all app.get() calls


def get_face_app() -> FaceAnalysis:
    """
    Return the global FaceAnalysis instance, creating it on first call.

    Uses ONNX Runtime with the CPU execution provider by default.  If a
    CUDA-capable GPU is available and onnxruntime-gpu is installed, swap
    ``providers`` to ``['CUDAExecutionProvider', 'CPUExecutionProvider']``.
    """
    global _face_app
    if _face_app is None:
        logger.info(
            "Initialising InsightFace model '%s' (root: %s) ...",
            INSIGHTFACE_MODEL_NAME,
            INSIGHTFACE_MODEL_ROOT,
        )
        start = time.perf_counter()
        _face_app = FaceAnalysis(
            name=INSIGHTFACE_MODEL_NAME,
            root=INSIGHTFACE_MODEL_ROOT,
            providers=["CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=DETECTION_THRESHOLD)
        elapsed = time.perf_counter() - start
        logger.info("InsightFace model ready (took %.1f s)", elapsed)
    return _face_app


def run_inference(img: np.ndarray) -> List[dict]:
    """
    Run detection + embedding extraction under the model lock.

    This is the **only** function that calls ``app.get()``.  Every
    caller — registration, attendance, and the multi-face recognition
    pipeline — goes through here.
    """
    with _model_lock:
        app = get_face_app()
        faces = app.get(img)
    # Filter faces below the detection threshold (belt-and-suspenders;
    # app.prepare already uses det_thresh, but we double-check).
    faces = [f for f in faces if f.get("det_score", 0) >= DETECTION_THRESHOLD]

    # Ensure every embedding is L2-normalised so that dot-product
    # comparisons behave as true cosine similarities.  Some InsightFace
    # ONNX exports emit un-normalised vectors with large magnitudes,
    # which silently breaks the fixed SIMILARITY_THRESHOLD (raw vectors
    # can produce scores ~100x the threshold → everything "matches").
    for face in faces:
        vec = face.get("embedding")
        if vec is None:
            continue
        vec = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        face["embedding"] = vec
    return faces


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def _exif_rotate(image_bytes: bytes) -> np.ndarray:
    """
    Decode via PIL to honour EXIF orientation, then convert to BGR.

    Mobile front cameras often write EXIF rotation tags (e.g. 6 = 90° CW).
    OpenCV's ``imdecode`` silently ignores these, so we use PIL.
    """
    from io import BytesIO

    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = 25_000_000  # guard against decompression bombs
    pil_image = Image.open(BytesIO(image_bytes))
    pil_image = ImageOps.exif_transpose(pil_image)
    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr


def decode_and_resize(image_bytes: bytes) -> np.ndarray:
    """
    Decode raw image bytes (JPEG / PNG) into a BGR numpy array,
    applying EXIF orientation, and down-scale if width exceeds
    ``MAX_IMAGE_WIDTH``.
    """
    # --- optional debug save (gated behind config flag) ---
    if DEBUG_SAVE_IMAGES:
        import os as _os

        _debug_dir = _os.path.join(_os.path.dirname(__file__), "..", ".debug_images")
        _os.makedirs(_debug_dir, exist_ok=True)
        _debug_path = _os.path.join(_debug_dir, "last_uploaded.jpg")
        with open(_debug_path, "wb") as _f:
            _f.write(image_bytes)
        logger.debug("Saved debug copy to %s (%d bytes)", _debug_path, len(image_bytes))

    img = _exif_rotate(image_bytes)

    height, width = img.shape[:2]
    if width > MAX_IMAGE_WIDTH:
        scale = MAX_IMAGE_WIDTH / float(width)
        new_height = int(height * scale)
        img = cv2.resize(img, (MAX_IMAGE_WIDTH, new_height), interpolation=cv2.INTER_AREA)
        logger.debug("Image resized: %dx%d → %dx%d", width, height, MAX_IMAGE_WIDTH, new_height)

    return img


# ---------------------------------------------------------------------------
# Detection + embedding  (backward-compatible signatures)
# ---------------------------------------------------------------------------
def detect_and_encode(
    img: np.ndarray,
    require_single_face: bool = True,
) -> Tuple[List[dict], Optional[List[np.ndarray]]]:
    """
    Run detection + feature extraction on a BGR image.

    Parameters
    ----------
    img : np.ndarray
        BGR image.
    require_single_face : bool
        When ``True`` (registration), raises if the image does not
        contain exactly one face.  When ``False`` (attendance), returns
        all detections.

    Returns
    -------
    faces : list of dict
        Each dict has ``bbox``, ``det_score``, ``embedding``, etc.
    embeddings : list of np.ndarray | None
        Normalised 512-d vectors.  Element ``i`` corresponds to
        ``faces[i]``.

    Raises
    ------
    ValueError
        If ``require_single_face`` is True and the image does not contain
        exactly one face, or if no embedding could be generated.
    """
    faces = run_inference(img)

    if require_single_face and len(faces) == 0:
        raise ValueError("No face detected in the image.")
    if require_single_face and len(faces) > 1:
        raise ValueError(
            f"Multiple faces ({len(faces)}) detected.  "
            "Please provide an image with exactly one face."
        )

    embeddings = [f["embedding"] for f in faces if f.get("embedding") is not None]
    if not embeddings:
        raise ValueError("Could not generate face embedding from the image.")

    return faces, embeddings


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def cosine_similarity(known_embedding: np.ndarray, unknown_embedding: np.ndarray) -> float:
    """
    Compute cosine similarity between two L2-normalised embeddings.
    Equivalent to ``np.dot(a, b)`` because vectors are unit-length.
    """
    return float(np.dot(known_embedding, unknown_embedding))


def find_best_match(
    unknown_embedding: np.ndarray,
    stored_embeddings: List[Tuple[dict, np.ndarray]],
    threshold: float | None = None,
) -> Optional[Tuple[dict, float]]:
    """
    Linear scan over ``stored_embeddings``.  Returns the best match
    above the configured ``SIMILARITY_THRESHOLD``, or ``None``.

    Kept for backward compatibility with ``/register_face`` and
    ``/mark_attendance``.  New code should use ``recognition.matcher.Matcher``.
    """
    from config import SIMILARITY_THRESHOLD

    floor = threshold if threshold is not None else SIMILARITY_THRESHOLD
    best_match: Optional[dict] = None
    best_similarity: float = floor

    for student, known_embedding in stored_embeddings:
        try:
            sim = cosine_similarity(known_embedding, unknown_embedding)
            if sim > best_similarity:
                best_similarity = sim
                best_match = student
        except Exception:
            logger.warning(
                "Skipping student id=%s due to invalid embedding.",
                student.get("id"),
                exc_info=True,
            )
            continue

    if best_match is not None:
        logger.info(
            "Best match: %s (similarity: %.4f)",
            best_match.get("cand_name", "unknown"),
            best_similarity,
        )
        return best_match, best_similarity

    logger.info("No match found (best similarity below threshold %.4f)", floor)
    return None
