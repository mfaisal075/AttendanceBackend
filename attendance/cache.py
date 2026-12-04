"""
Per-tenant TTL cache for attendance deduplication.

Prevents the same student from being marked repeatedly within a
configurable cooldown window (default 45 s).  This is a *fast*
in-memory guard; the authoritative daily check remains in MySQL.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class AttendanceCache:
    """
    A simple TTL cache keyed by ``(tenant_db_name, candidate_id)``.

    - ``can_mark()`` returns ``True`` only if the key is absent or
      its TTL has expired.
    - ``mark()`` stamps the current monotonic time for the key.
    - Expired entries are evicted lazily on ``can_mark()`` calls.
    """

    def __init__(self, ttl_seconds: float = 45.0) -> None:
        self._ttl = ttl_seconds
        self._cache: Dict[Tuple[str, int], float] = {}   # (db_name, cand_id) → monotonic ts
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def can_mark(self, db_name: str, cand_id: int) -> bool:
        """
        Return ``True`` if the candidate is NOT in cooldown —
        i.e. attendance may be marked.
        """
        key = (db_name, cand_id)
        now = time.monotonic()
        with self._lock:
            ts = self._cache.get(key)
            if ts is None:
                return True
            if now - ts >= self._ttl:
                del self._cache[key]
                return True
            return False

    def mark(self, db_name: str, cand_id: int) -> None:
        """Record that attendance was just marked (or enqueued) for this candidate."""
        key = (db_name, cand_id)
        with self._lock:
            self._cache[key] = time.monotonic()

    def unmark(self, db_name: str, cand_id: int) -> None:
        """
        Remove the cooldown entry for a candidate — used when the worker
        fails to persist attendance so the candidate can be retried on
        the next frame without waiting for TTL expiry.
        """
        key = (db_name, cand_id)
        with self._lock:
            self._cache.pop(key, None)

    def remaining_seconds(self, db_name: str, cand_id: int) -> float:
        """Seconds until this candidate's cooldown expires (0 = expired / absent)."""
        key = (db_name, cand_id)
        now = time.monotonic()
        with self._lock:
            ts = self._cache.get(key)
            if ts is None:
                return 0.0
            remaining = self._ttl - (now - ts)
            return max(0.0, remaining)

    def evict_expired(self) -> int:
        """Purge all expired entries.  Returns the count of removed entries."""
        now = time.monotonic()
        removed = 0
        with self._lock:
            expired = [
                k for k, ts in self._cache.items()
                if now - ts >= self._ttl
            ]
            for k in expired:
                del self._cache[k]
                removed += 1
        if removed:
            logger.debug("AttendanceCache: evicted %d expired entries", removed)
        return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def ttl(self) -> float:
        return self._ttl
