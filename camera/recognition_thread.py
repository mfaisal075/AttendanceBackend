"""
Recognition thread — consumes frames from a ``FrameSlot``, runs
InsightFace detection + embedding, matches against the embedding
cache, and enqueues attendance jobs.

This is the heart of the real-time multi-person pipeline.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from attendance.cache import AttendanceCache
from attendance.queue import AttendanceJob, AttendanceQueue
from cache.embedding_cache import TenantSnapshot
from camera.frameslot import FrameSlot
from config import FRAME_PROCESS_WIDTH, FRAME_SKIP
from recognition.engine import run_inference
from recognition.matcher import Matcher, MatchResult
from recognition.tracker import (
    RecognitionEvent,
    RecognizedStudent,
    RecognitionTracker,
)

logger = logging.getLogger(__name__)

# Callable that returns the current tenant snapshot (or None if not loaded)
TenantProvider = Callable[[], Optional[TenantSnapshot]]


class RecognitionThread(threading.Thread):
    """
    Drains the latest frame from *slot* at its own pace, skipping
    every ``FRAME_SKIP``-th frame.

    Each processed frame:
      1. Resize to ``FRAME_PROCESS_WIDTH``
      2. Run InsightFace detection + embedding (under model lock)
      3. Match each face against the embedding cache
      4. For matched faces not in the attendance cooldown: enqueue job
      5. Emit a ``RecognitionEvent`` to the tracker
    """

    def __init__(
        self,
        slot: FrameSlot,
        tenant_provider: TenantProvider,
        matcher: Matcher,
        attendance_queue: AttendanceQueue,
        attendance_cache: AttendanceCache,
        tracker: RecognitionTracker,
        db_name: str,
        db_username: str,
        db_password: str,
        source_label: str = "usb",
        frame_skip: int = FRAME_SKIP,
        process_width: int = FRAME_PROCESS_WIDTH,
    ) -> None:
        super().__init__(daemon=True, name="recognition-thread")
        self._slot = slot
        self._tenant_provider = tenant_provider
        self._matcher = matcher
        self._att_queue = attendance_queue
        self._att_cache = attendance_cache
        self._tracker = tracker
        self._db_name = db_name
        self._db_username = db_username
        self._db_password = db_password
        self._source_label = source_label
        self._frame_skip = max(1, frame_skip)
        self._process_width = process_width
        self._stop_event = threading.Event()
        self._frame_seq: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Main processing loop."""
        logger.info(
            "RecognitionThread: started (frame_skip=%d, process_width=%d)",
            self._frame_skip, self._process_width,
        )

        while not self._stop_event.is_set():
            frame = self._slot.latest()
            if frame is None:
                time.sleep(0.05)
                continue

            self._frame_seq += 1
            self._tracker.bump(frames_captured=1)

            if self._frame_seq % self._frame_skip != 0:
                self._tracker.bump(frames_skipped=1)
                continue

            self._process_frame(frame)

        logger.info("RecognitionThread: stopped (processed %d frames)", self._frame_seq)

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the loop to exit and join the thread."""
        self._stop_event.set()
        self.join(timeout=timeout)

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------
    def _process_frame(self, frame: np.ndarray) -> None:
        t0 = time.perf_counter()

        # 1. Resize for consistent inference speed
        h, w = frame.shape[:2]
        if w != self._process_width:
            scale = self._process_width / float(w)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (self._process_width, new_h), interpolation=cv2.INTER_AREA)

        # 2. Detection + embedding (under model lock)
        try:
            faces = run_inference(frame)
        except Exception as exc:
            logger.error("RecognitionThread: inference error — %s", exc)
            return

        inference_ms = (time.perf_counter() - t0) * 1000.0
        self._tracker.set_inference_ms(inference_ms)

        if not faces:
            self._tracker.bump(frames_processed=1)
            return

        face_count = len(faces)
        self._tracker.bump(frames_processed=1, faces_detected=face_count)

        # 3. Get the current tenant snapshot (lock-free read)
        snapshot = self._tenant_provider()
        if snapshot is None or snapshot.size == 0:
            self._tracker.bump(unknown=face_count)
            self._tracker.add_event(
                RecognitionEvent(
                    ts=time.monotonic(),
                    tenant=self._db_name,
                    source=self._source_label,
                    frame_seq=self._frame_seq,
                    faces_detected=face_count,
                    recognized=[],
                    unknown_count=face_count,
                    inference_ms=inference_ms,
                )
            )
            return

        # 4. Match + enqueue (each face is independent)
        recognized: list[RecognizedStudent] = []
        unknown_count = 0
        enqueued = 0
        dropped = 0

        for face in faces:
            emb = face.get("embedding")
            if emb is None:
                unknown_count += 1
                continue

            match = self._matcher.find_best(
                emb, snapshot.similarity_index, snapshot.students,
            )

            if match is None:
                unknown_count += 1
                continue

            recognized.append(
                RecognizedStudent(
                    name=match.name, cand_id=match.cand_id,
                    similarity=match.similarity,
                )
            )

            if not self._att_cache.can_mark(self._db_name, match.cand_id):
                continue

            # Mark the TTL cache immediately to prevent duplicate enqueues
            # from subsequent frames within the cooldown window.
            self._att_cache.mark(self._db_name, match.cand_id)

            job = AttendanceJob(
                tenant=self._db_name,
                db_name=self._db_name,
                db_username=self._db_username,
                db_password=self._db_password,
                student=match.student,
                similarity=match.similarity,
                detected_at=time.monotonic(),
            )
            if self._att_queue.put_nowait(job):
                enqueued += 1
            else:
                # Queue full — unmark so the next frame can retry
                self._att_cache.unmark(self._db_name, match.cand_id)
                dropped += 1

        if enqueued:
            self._tracker.bump(attendance_enqueued=enqueued)
        if dropped:
            self._tracker.bump(attendance_dropped=dropped)
        self._tracker.bump(recognized=len(recognized), unknown=unknown_count)

        # 5. Emit recognition event
        self._tracker.add_event(
            RecognitionEvent(
                ts=time.monotonic(),
                tenant=self._db_name,
                source=self._source_label,
                frame_seq=self._frame_seq,
                faces_detected=face_count,
                recognized=recognized,
                unknown_count=unknown_count,
                inference_ms=inference_ms,
            )
        )

        # Structured log
        if recognized:
            names = ", ".join(r.name for r in recognized)
            logger.info(
                "Frame #%d: %d face(s) → recognized [%s]  (%.0f ms)",
                self._frame_seq, face_count, names, inference_ms,
            )
        if unknown_count:
            logger.info(
                "Frame #%d: %d unknown face(s)  (%.0f ms)",
                self._frame_seq, unknown_count, inference_ms,
            )
