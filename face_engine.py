"""
Legacy shim — delegates to recognition.engine so existing imports keep working.

Prefer importing from ``recognition.engine`` directly in new code.
"""

# noinspection PyUnresolvedReferences
from recognition.engine import (  # noqa: F401
    cosine_similarity,
    decode_and_resize,
    detect_and_encode,
    find_best_match,
    get_face_app,
    run_inference,
)
