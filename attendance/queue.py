"""
Producer-consumer queue for attendance writes.

The recognition pipeline enqueues ``AttendanceJob`` items without
blocking; one or more background worker threads drain the queue
and write to MySQL.  This prevents slow database I/O from dropping
camera frames.
"""

from __future__ import annotations

import logging
import queue
from dataclasses import dataclass, field
from typing import Any, Dict

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttendanceJob:
    """A single attendance-mark request produced by the recognition loop."""

    tenant: str            # db_name
    db_name: str
    db_username: str
    db_password: str
    student: Dict[str, Any]  # full candidate row (id, cand_name, cand_* ids …)
    similarity: float
    detected_at: float      # time.monotonic() when the face was detected
    laravel_url: str = ""


class AttendanceQueue:
    """
    Bounded, thread-safe queue of ``AttendanceJob`` items.

    ``put_nowait`` returns ``False`` when the queue is full so the
    pipeline can count dropped items instead of blocking.
    """

    def __init__(self, maxsize: int = 256) -> None:
        self._q: queue.Queue[AttendanceJob] = queue.Queue(maxsize=maxsize)

    def put_nowait(self, job: AttendanceJob) -> bool:
        """
        Enqueue *job* without blocking.  Returns ``False`` if the
        queue is full (job is dropped).
        """
        try:
            self._q.put_nowait(job)
            return True
        except queue.Full:
            logger.warning("AttendanceQueue full (%d) — dropping job for '%s'",
                           self._q.maxsize, job.student.get("cand_name"))
            return False

    def get(self, timeout: float = 1.0) -> AttendanceJob | None:
        """Dequeue a job, waiting up to *timeout* seconds."""
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def qsize(self) -> int:
        return self._q.qsize()

    def task_done(self) -> None:
        self._q.task_done()

    def join(self, timeout: float | None = None) -> None:
        """Block until all queued items have been processed."""
        remaining = timeout
        deadline = None if timeout is None else __import__("time").monotonic() + timeout
        while self._q.unfinished_tasks > 0:
            try:
                self._q.join()
                break
            except Exception:
                if deadline is not None:
                    remaining = deadline - __import__("time").monotonic()
                    if remaining <= 0:
                        break
