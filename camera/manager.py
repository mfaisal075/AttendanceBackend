"""
Camera manager — singleton registry for active camera sessions.

Provides ``start`` / ``stop`` / ``status`` endpoints consumed by the
``/camera/*`` API routes.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List

from attendance.cache import AttendanceCache
from attendance.queue import AttendanceQueue
from cache.embedding_cache import EmbeddingCache
from camera.session import CameraSession
from camera.source import CameraSource, parse_camera_source
from recognition.matcher import Matcher
from recognition.tracker import RecognitionTracker

logger = logging.getLogger(__name__)


class CameraManager:
    """
    Thread-safe registry of ``CameraSession`` objects.

    Intended as a process-wide singleton wired in ``main.py`` and
    accessed by API handlers via FastAPI dependency injection.
    """

    def __init__(
        self,
        embedding_cache: EmbeddingCache,
        attendance_cache: AttendanceCache,
        attendance_queue: AttendanceQueue,
        matcher: Matcher,
        tracker: RecognitionTracker,
    ) -> None:
        self._embedding_cache = embedding_cache
        self._attendance_cache = attendance_cache
        self._attendance_queue = attendance_queue
        self._matcher = matcher
        self._tracker = tracker
        self._sessions: Dict[str, CameraSession] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(
        self,
        source_raw: str,
        db_name: str,
        db_username: str,
        db_password: str,
    ) -> CameraSession:
        """
        Parse *source_raw*, create a ``CameraSession``, and start it.

        Returns the running session.  Raises ``ValueError`` for invalid
        sources; raises ``RuntimeError`` if the tenant has no registered
        embeddings (the camera would never recognize anyone).
        """
        source = parse_camera_source(source_raw)

        session = CameraSession(
            source=source,
            db_name=db_name,
            db_username=db_username,
            db_password=db_password,
            embedding_cache=self._embedding_cache,
            attendance_cache=self._attendance_cache,
            attendance_queue=self._attendance_queue,
            matcher=self._matcher,
            tracker=self._tracker,
        )

        session.start()

        with self._lock:
            self._sessions[session.session_id] = session

        logger.info(
            "CameraManager: session %s started (source='%s', tenant='%s')",
            session.session_id, source.raw, db_name,
        )
        return session

    def stop(self, session_id: str | None = None) -> int:
        """
        Stop one session (by id) or all sessions.  Returns the count
        of sessions that were stopped.
        """
        with self._lock:
            if session_id is not None:
                session = self._sessions.pop(session_id, None)
                if session is None:
                    return 0
                session.stop()
                return 1

            count = len(self._sessions)
            for s in list(self._sessions.values()):
                s.stop()
            self._sessions.clear()
            return count

    def stop_all(self) -> int:
        """Convenience alias for ``stop()`` (stop all)."""
        return self.stop(session_id=None)

    def status(self, session_id: str | None = None) -> Dict[str, Any]:
        """
        Return status for one session or all sessions.

        The response includes per-session info plus global tracker stats.
        """
        with self._lock:
            if session_id is not None:
                session = self._sessions.get(session_id)
                if session is None:
                    return {"error": f"Session '{session_id}' not found"}
                return {
                    "sessions": [session.status()],
                    "tracker": self._tracker.snapshot(),
                }

            sessions_status = [s.status() for s in self._sessions.values()]
            return {
                "sessions": sessions_status,
                "session_count": len(sessions_status),
                "tracker": self._tracker.snapshot(),
            }

    def get_session(self, session_id: str) -> CameraSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)
