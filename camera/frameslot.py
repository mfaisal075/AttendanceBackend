"""
Thread-safe "latest frame" slot.

The capture thread writes each new frame here; the recognition thread
reads the most recent one at its own pace.  Old frames are silently
overwritten — no backlog builds up.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np


class FrameSlot:
    """
    Holds the single most-recent frame.  The producer calls ``publish()``;
    the consumer calls ``latest()``.  Both are lock-guarded and return
    immediately.
    """

    def __init__(self) -> None:
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._counter: int = 0

    def publish(self, frame: np.ndarray) -> int:
        """
        Store *frame* and return the current sequence number.
        The caller should make a copy if it intends to mutate the
        array afterwards (``cv2.VideoCapture.read()`` reuses its
        internal buffer, so callers typically *must* copy).
        """
        with self._lock:
            self._frame = frame.copy()
            self._counter += 1
            return self._counter

    def latest(self) -> Optional[np.ndarray]:
        """Return the most-recently published frame, or ``None``."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def counter(self) -> int:
        with self._lock:
            return self._counter
