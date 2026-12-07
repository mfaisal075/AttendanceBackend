"""
Thread-safe in-memory embedding cache with copy-on-write semantics.

On every frame the recognition pipeline reads the latest snapshot
**without acquiring a lock**.  When a face is registered (or the cache
is refreshed), a new immutable snapshot is built and atomically swapped
in under a short write-lock — so readers never see a torn state.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from recognition.matcher import BruteForceIndex, SimilarityIndex, make_default_index

logger = logging.getLogger(__name__)

# Type alias for the DB-fetcher callback
DbFetcher = Callable[[str, str, str], List[Dict[str, Any]]]


# ---------------------------------------------------------------------------
# Encoding parsing (shared with other modules)
# ---------------------------------------------------------------------------
def parse_face_encoding(raw: str) -> List[np.ndarray]:
    """
    Parse a ``face_encoding`` JSON value into a list of L2-normalised
    512-d embeddings.

    Accepts both the legacy single-vector form ``[f0, f1, …]`` and the
    multi-template form ``[[f0, …], [f1, …], …]`` (one per image/angle).
    Returns an empty list when the value is unparseable or malformed.
    """
    try:
        arr = np.asarray(json.loads(raw), dtype=np.float32)
    except (json.JSONDecodeError, TypeError, ValueError):
        return []

    if arr.ndim == 1 and arr.shape[0] == 512:
        vecs = [arr]
    elif arr.ndim == 2 and arr.shape[1] == 512 and arr.shape[0] > 0:
        vecs = [arr[i] for i in range(arr.shape[0])]
    else:
        return []

    result: List[np.ndarray] = []
    for vec in vecs:
        # Ensure L2-normalised (InsightFace already normalises, but
        # stored data may have accumulated floating-point drift).
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        else:
            continue
        result.append(vec.astype(np.float32))
    return result


# ---------------------------------------------------------------------------
# Immutable tenant snapshot
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TenantSnapshot:
    """An immutable snapshot of one tenant's registered embeddings."""

    tenant: str                                    # db_name
    students: List[Dict[str, Any]]                 # aligned with embeddings
    embeddings: np.ndarray                         # (N, 512) L2-normalised
    similarity_index: SimilarityIndex              # built from embeddings
    loaded_at: float                               # time.monotonic()

    @property
    def size(self) -> int:
        return len(self.students)


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------
class EmbeddingCache:
    """
    Per-tenant cache of student face embeddings.

    Reads are **lock-free**: callers get a reference to a ``TenantSnapshot``
    which is never mutated in-place.  Writes (load / invalidate / refresh)
    build a new snapshot and swap the reference under a lock.
    """

    def __init__(
        self,
        db_fetcher: DbFetcher,
        index_factory: Callable[[], SimilarityIndex] = make_default_index,
    ) -> None:
        self._db_fetcher = db_fetcher
        self._index_factory = index_factory
        self._entries: Dict[str, TenantSnapshot] = {}
        self._write_lock = threading.Lock()
        # Per-tenant reload lock prevents thundering-herd DB reloads
        self._reload_locks: Dict[str, threading.Lock] = {}
        self._reload_locks_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(self, tenant: str) -> Optional[TenantSnapshot]:
        """Lock-free read — returns the current snapshot or ``None``."""
        return self._entries.get(tenant)

    def ensure_loaded(
        self,
        tenant: str,
        db_name: str,
        db_user: str,
        db_pass: str,
        laravel_url: str = "",
    ) -> TenantSnapshot:
        """
        Return the snapshot for *tenant*, loading it from the database
        if not already present.  Uses a per-tenant lock to avoid
        thundering-herd reloads.
        """
        existing = self.get(tenant)
        if existing is not None:
            return existing

        with self._reload_locks_lock:
            if tenant not in self._reload_locks:
                self._reload_locks[tenant] = threading.Lock()

        with self._reload_locks[tenant]:
            # Double-check after acquiring the reload lock
            existing = self.get(tenant)
            if existing is not None:
                return existing
            return self.load(tenant, db_name, db_user, db_pass, laravel_url=laravel_url)

    def load(
        self,
        tenant: str,
        db_name: str,
        db_user: str,
        db_pass: str,
        laravel_url: str = "",
    ) -> TenantSnapshot:
        """
        Fetch all registered students from the database, build the
        index, and swap in a new snapshot.
        """
        logger.info("Loading embeddings for tenant '%s' …", tenant)
        start = time.perf_counter()

        rows = self._db_fetcher(db_name, db_user, db_pass, laravel_url=laravel_url)
        students, embeddings = self._deserialize(rows)

        if not students:
            logger.warning("Tenant '%s': no registered students found.", tenant)

        snapshot = self._build_snapshot(tenant, students, embeddings)
        with self._write_lock:
            self._entries[tenant] = snapshot

        elapsed = time.perf_counter() - start
        logger.info(
            "Tenant '%s': loaded %d embeddings in %.2f s",
            tenant, snapshot.size, elapsed,
        )
        return snapshot

    def invalidate(self, tenant: str) -> None:
        """Remove the cached snapshot for *tenant* (e.g. after registration)."""
        with self._write_lock:
            if tenant in self._entries:
                del self._entries[tenant]
                logger.info("Tenant '%s': embedding cache invalidated.", tenant)

    def refresh(self, tenant: str, db_name: str, db_user: str, db_pass: str) -> TenantSnapshot:
        """Force-reload the snapshot for *tenant*."""
        with self._reload_locks_lock:
            if tenant not in self._reload_locks:
                self._reload_locks[tenant] = threading.Lock()

        with self._reload_locks[tenant]:
            return self.load(tenant, db_name, db_user, db_pass)

    def snapshot_metrics(self) -> Dict[str, Any]:
        """Return a summary of all cached tenants."""
        with self._write_lock:
            return {
                tenant: {"size": snap.size, "loaded_at": snap.loaded_at}
                for tenant, snap in self._entries.items()
            }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    @staticmethod
    def _deserialize(rows: List[Dict[str, Any]]) -> tuple:
        """
        Parse JSON ``face_encoding`` columns into a numpy array.

        A candidate storing several templates (one per image/angle) is
        expanded to one aligned ``(student, vector)`` pair per template,
        so the similarity index contains every angle.  Rows with invalid
        encodings are logged and skipped.
        """
        students: List[Dict[str, Any]] = []
        vecs: List[np.ndarray] = []

        for row in rows:
            raw = row.get("face_encoding")
            if not raw:
                continue
            parsed_vecs = parse_face_encoding(raw)
            if not parsed_vecs:
                logger.warning(
                    "Student id=%s: invalid face_encoding — skipped.",
                    row.get("id"),
                )
                continue
            # Each template gets its own row in the index; they all point
            # back to the same student so matches remain unambiguous.
            for vec in parsed_vecs:
                students.append(row)
                vecs.append(vec)

        if vecs:
            matrix = np.stack(vecs, axis=0).astype(np.float32)
        else:
            matrix = np.empty((0, 512), dtype=np.float32)
        return students, matrix

    def _build_snapshot(
        self,
        tenant: str,
        students: List[Dict[str, Any]],
        embeddings: np.ndarray,
    ) -> TenantSnapshot:
        """Build a ``TenantSnapshot`` including the similarity index."""
        index = self._index_factory()
        if embeddings.shape[0] > 0:
            index.build(embeddings)
        return TenantSnapshot(
            tenant=tenant,
            students=students,
            embeddings=embeddings,
            similarity_index=index,
            loaded_at=time.monotonic(),
        )
