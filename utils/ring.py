"""
Thread-safe bounded ring buffer (FIFO).
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, List


class RingBuffer:
    """
    A thread-safe, fixed-capacity buffer.  When full, the oldest item
    is silently dropped to make room.
    """

    def __init__(self, maxlen: int = 100) -> None:
        self._maxlen = maxlen
        self._deque: deque[Any] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, item: Any) -> None:
        """Append *item*; drops the oldest entry if the buffer is full."""
        with self._lock:
            self._deque.append(item)

    def snapshot(self) -> List[Any]:
        """Return a shallow copy of the current contents (newest last)."""
        with self._lock:
            return list(self._deque)

    def __len__(self) -> int:
        with self._lock:
            return len(self._deque)

    def clear(self) -> None:
        """Empty the buffer."""
        with self._lock:
            self._deque.clear()
