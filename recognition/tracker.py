"""
Live-event tracker for the real-time recognition pipeline.

Collects per-frame ``RecognitionEvent`` items and per-attendance
``AttendanceLiveEvent`` items in thread-safe ring buffers so the
``/recognized/live`` and ``/attendance/live`` APIs can poll them
without blocking the pipeline.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

from utils.ring import RingBuffer


# ---------------------------------------------------------------------------
# Event dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecognizedStudent:
    name: str
    cand_id: int
    similarity: float


@dataclass(frozen=True)
class RecognitionEvent:
    """Emitted once per processed frame."""
    ts: float
    tenant: str
    source: str                  # "usb", "ip_camera", etc.
    frame_seq: int
    faces_detected: int
    recognized: List[RecognizedStudent]
    unknown_count: int
    inference_ms: float


@dataclass(frozen=True)
class AttendanceLiveEvent:
    """Emitted when an attendance outcome is determined."""
    ts: float
    tenant: str
    name: str
    cand_id: int
    similarity: float
    outcome: str                 # "marked" | "duplicate_ttl" | "duplicate_daily" | "failed"


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
class RecognitionTracker:
    """
    Thread-safe accumulator for live pipeline statistics.

    - ``events`` and ``attendance`` are fixed-size ring buffers.
    - ``counters`` is a simple dict of monotonically-increasing counts.
    - ``last_inference_ms`` tracks the most recent inference wall-time.
    """

    def __init__(self, maxlen: int = 100) -> None:
        self._events = RingBuffer(maxlen)
        self._attendance = RingBuffer(maxlen)
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = {
            "frames_captured": 0,
            "frames_processed": 0,
            "frames_skipped": 0,
            "faces_detected": 0,
            "recognized": 0,
            "unknown": 0,
            "attendance_enqueued": 0,
            "attendance_dropped": 0,
        }
        self._last_inference_ms: float = 0.0
        self._started_at: float = time.monotonic()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def add_event(self, evt: RecognitionEvent) -> None:
        self._events.append(evt)

    def add_attendance(
        self, ts: float, tenant: str, name: str, cand_id: int,
        similarity: float, outcome: str,
    ) -> None:
        self._attendance.append(
            AttendanceLiveEvent(
                ts=ts, tenant=tenant, name=name,
                cand_id=cand_id, similarity=similarity, outcome=outcome,
            )
        )

    # ------------------------------------------------------------------
    # Counters
    # ------------------------------------------------------------------
    def bump(self, **counts: int) -> None:
        """Atomically increment one or more counters."""
        with self._lock:
            for key, delta in counts.items():
                self._counters[key] = self._counters.get(key, 0) + delta

    def set_inference_ms(self, ms: float) -> None:
        with self._lock:
            self._last_inference_ms = ms

    # ------------------------------------------------------------------
    # Snapshots (for API consumers)
    # ------------------------------------------------------------------
    def recent_events(self) -> List[RecognitionEvent]:
        return self._events.snapshot()

    def recent_attendance(self) -> List[AttendanceLiveEvent]:
        return self._attendance.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        """Return a complete statistics snapshot."""
        with self._lock:
            counters = dict(self._counters)
            last_inf = self._last_inference_ms
        uptime = time.monotonic() - self._started_at
        fps = counters["frames_processed"] / uptime if uptime > 0 else 0.0
        return {
            "uptime_seconds": round(uptime, 1),
            "fps": round(fps, 1),
            "last_inference_ms": round(last_inf, 1),
            "counters": counters,
        }
