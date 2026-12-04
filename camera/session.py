"""
Camera session — bundles capture + recognition threads for a single
camera source + tenant pairing.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict

from attendance.cache import AttendanceCache
from attendance.queue import AttendanceQueue
from cache.embedding_cache import EmbeddingCache, TenantSnapshot
from camera.capture_thread import CaptureThread
from camera.frameslot import FrameSlot
from camera.recognition_thread import RecognitionThread
from camera.source import CameraSource
from recognition.matcher import Matcher
from recognition.tracker import RecognitionTracker

logger = logging.getLogger(__name__)


class CameraSession:
    """
    Manages the lifecycle of one camera→recognition→attendance pipeline.

    Each session is tied to a specific tenant (school database).
    Multiple sessions may run concurrently (e.g. two IP cameras),
    but all share the global model lock and shared caches.
    """

    def __init__(
        self,
        source: CameraSource,
        db_name: str,
        db_username: str,
        db_password: str,
        embedding_cache: EmbeddingCache,
        attendance_cache: AttendanceCache,
        attendance_queue: AttendanceQueue,
        matcher: Matcher,
        tracker: RecognitionTracker,
    ) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self._source = source
        self._db_name = db_name
        self._db_username = db_username
        self._db_password = db_password
        self._embedding_cache = embedding_cache
        self._attendance_cache = attendance_cache
        self._attendance_queue = attendance_queue
        self._matcher = matcher
        self._tracker = tracker

        self._slot = FrameSlot()
        self._capture: CaptureThread | None = None
        self._recognition: RecognitionThread | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start capture and recognition threads."""
        if self._running:
            logger.warning("CameraSession %s: already running", self.session_id)
            return

        # Ensure tenant embeddings are loaded.  If the DB is temporarily
        # unavailable (rate-limited, network blip), log the error but
        # start the camera anyway — the recognition thread will try again
        # on every frame and the cache will self-heal once the DB recovers.
        snapshot = None
        try:
            snapshot = self._embedding_cache.ensure_loaded(
                self._db_name, self._db_name, self._db_username, self._db_password,
            )
        except Exception as exc:
            logger.error(
                "CameraSession %s: could not load embeddings — %s.  "
                "Camera will start but recognition is disabled until the cache loads.",
                self.session_id, exc,
            )

        # Tenant provider closure for the recognition thread
        def tenant_provider() -> TenantSnapshot | None:
            return self._embedding_cache.get(self._db_name)

        self._capture = CaptureThread(
            source=self._source,
            slot=self._slot,
        )
        self._recognition = RecognitionThread(
            slot=self._slot,
            tenant_provider=tenant_provider,
            matcher=self._matcher,
            attendance_queue=self._attendance_queue,
            attendance_cache=self._attendance_cache,
            tracker=self._tracker,
            db_name=self._db_name,
            db_username=self._db_username,
            db_password=self._db_password,
            source_label=self._source.kind,
        )

        self._capture.start()
        self._recognition.start()
        self._running = True

        logger.info(
            "CameraSession %s: started (%s, tenant='%s', %d cached embeddings)",
            self.session_id, self._source.raw, self._db_name, snapshot.size if snapshot else 0,
        )

    def stop(self, timeout: float = 5.0) -> None:
        """Stop recognition first, then capture, then join threads."""
        if not self._running:
            return

        if self._recognition:
            self._recognition.stop(timeout=timeout)
            self._recognition = None
        if self._capture:
            self._capture.stop(timeout=timeout)
            self._capture = None

        self._running = False
        logger.info("CameraSession %s: stopped", self.session_id)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "source": self._source.raw,
            "source_kind": self._source.kind,
            "tenant": self._db_name,
            "running": self._running,
            "frames_captured": self._slot.counter,
        }

    @property
    def is_running(self) -> bool:
        return self._running
