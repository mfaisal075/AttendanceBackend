"""
Background DB writer for attendance records.

One or more worker threads drain the ``AttendanceQueue`` and insert
into MySQL with configurable retries.  This decouples the recognition
pipeline from WAN database latency.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from database import PermanentAttendanceError, check_attendance_exists, insert_attendance

from .cache import AttendanceCache
from .queue import AttendanceJob, AttendanceQueue

logger = logging.getLogger(__name__)


class AttendanceWorker:
    """
    Consumes ``AttendanceJob`` items from a shared queue and writes them
    to the database with retry + backoff.

    Two-layer duplicate protection:
      1. In-memory ``AttendanceCache`` (fast cooldown guard).
      2. MySQL ``check_attendance_exists`` (authoritative once-per-day guard).
    """

    def __init__(
        self,
        queue: AttendanceQueue,
        attendance_cache: AttendanceCache,
        tracker: Optional["RecognitionTracker"] = None,  # noqa: F821
        worker_count: int = 1,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ) -> None:
        self._queue = queue
        self._att_cache = attendance_cache
        self._tracker = tracker
        self._worker_count = max(1, worker_count)
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Launch worker daemon threads."""
        for i in range(self._worker_count):
            t = threading.Thread(
                target=self._consume,
                name=f"attendance-writer-{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        logger.info("AttendanceWorker: %d consumer(s) started", self._worker_count)

    def stop(self, drain_timeout: float = 5.0) -> None:
        """
        Signal workers to stop, wait for the queue to drain
        (up to *drain_timeout* seconds), then join threads.
        """
        self._stop_event.set()
        deadline = time.monotonic() + drain_timeout
        while self._queue.qsize() > 0 and time.monotonic() < deadline:
            time.sleep(0.1)
        remaining = max(0.0, deadline - time.monotonic())
        for t in self._threads:
            t.join(timeout=remaining)
        logger.info(
            "AttendanceWorker: stopped (queue had %d items remaining)",
            self._queue.qsize(),
        )

    # ------------------------------------------------------------------
    # Consumer loop
    # ------------------------------------------------------------------
    def _consume(self) -> None:
        """Drain the queue indefinitely until stopped."""
        while not self._stop_event.is_set():
            job = self._queue.get(timeout=0.5)
            if job is None:
                continue
            self._process_job(job)
            self._queue.task_done()

    def _process_job(self, job: AttendanceJob) -> None:
        """
        Process a single attendance job with retry + backoff.

        Duplicate guard:
          - MySQL daily check (CURDATE) — authoritative once-per-day guard.

        The in-memory TTL cooldown is handled at **enqueue time** by the
        recognition pipeline; by the time a job reaches the worker the
        cooldown has already been stamped.
        """
        cand_id = int(job.student["id"])
        student_name = job.student.get("cand_name", "?")

        # --- MySQL daily check + insert with retry ---
        last_error: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                already = check_attendance_exists(
                    job.db_name, job.db_username, job.db_password, cand_id,
                )
                if already:
                    logger.info(
                        "AttendanceWorker: duplicate (DB daily) — '%s' (id=%s)",
                        student_name, cand_id,
                    )
                    self._record(job, "duplicate_daily")
                    return

                outcome = insert_attendance(
                    job.db_name,
                    job.db_username,
                    job.db_password,
                    job.student,
                    laravel_url=job.laravel_url,
                )
                if outcome == "already_marked":
                    logger.info(
                        "AttendanceWorker: duplicate (DB daily) — '%s' (id=%s)",
                        student_name, cand_id,
                    )
                    self._record(job, "duplicate_daily")
                    return
                logger.info(
                    "AttendanceWorker: marked — '%s' (id=%s, sim=%.3f)",
                    student_name, cand_id, job.similarity,
                )
                self._record(job, "marked")
                return

            except PermanentAttendanceError as exc:
                logger.error(
                    "AttendanceWorker: non-retryable error for '%s' (id=%s): %s",
                    student_name, cand_id, exc,
                )
                self._att_cache.unmark(job.tenant, cand_id)
                self._record(job, "failed")
                return

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "AttendanceWorker: attempt %d/%d failed for '%s': %s",
                    attempt, self._max_retries, student_name, exc,
                )
                if attempt < self._max_retries:
                    time.sleep(self._retry_backoff * attempt)

        # All retries exhausted — unmark the TTL cache so the student
        # can be retried on the next frame without waiting for cooldown.
        self._att_cache.unmark(job.tenant, cand_id)
        logger.error(
            "AttendanceWorker: FAILED after %d retries — '%s' (id=%s): %s",
            self._max_retries, student_name, cand_id, last_error,
        )
        self._record(job, "failed")

    def _record(self, job: AttendanceJob, outcome: str) -> None:
        """Record the outcome in the tracker (if available)."""
        if self._tracker is not None:
            self._tracker.add_attendance(
                ts=time.monotonic(),
                tenant=job.tenant,
                name=job.student.get("cand_name", "?"),
                cand_id=int(job.student["id"]),
                similarity=job.similarity,
                outcome=outcome,
            )
