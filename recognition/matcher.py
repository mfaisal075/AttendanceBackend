"""
Similarity search layer — FAISS-ready abstraction over embedding comparison.

The default ``BruteForceIndex`` uses vectorised numpy dot products
(== cosine similarity for L2-normalised vectors).  When ``faiss-cpu``
is installed, ``FAISSIndex`` provides sub-linear nearest-neighbour
search for large candidate sets (>10k).

Usage::

    index = BruteForceIndex()
    index.build(embeddings)       # (N, 512) float32, L2-normalised
    scores, idxs = index.search(query, k=1)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Similarity index protocol
# ---------------------------------------------------------------------------
class SimilarityIndex(ABC):
    """Abstract interface for embedding vector search."""

    @abstractmethod
    def build(self, embeddings: np.ndarray) -> None:
        """Build the index from an (N, D) float32 matrix."""

    @abstractmethod
    def search(self, query: np.ndarray, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return ``(scores, indices)`` where *scores* are descending
        similarity values and *indices* point into the built matrix.
        ``indices[i] == -1`` means no candidate found.
        """

    @abstractmethod
    def size(self) -> int:
        """Number of vectors in the index."""


# ---------------------------------------------------------------------------
# Brute-force (numpy) — always available
# ---------------------------------------------------------------------------
class BruteForceIndex(SimilarityIndex):
    """
    Vectorised dot-product search.  O(N·D) per query — fine for
    up to ~5k candidates on CPU.
    """

    def __init__(self) -> None:
        self._matrix: Optional[np.ndarray] = None

    def build(self, embeddings: np.ndarray) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2-D embeddings, got {embeddings.ndim}-D")
        self._matrix = embeddings.astype(np.float32, copy=False)

    def search(self, query: np.ndarray, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        if self._matrix is None or self._matrix.shape[0] == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

        # Dot product = cosine similarity for L2-normalised vectors
        scores = np.dot(self._matrix, query.astype(np.float32))  # (N,)
        if k >= self._matrix.shape[0]:
            top = np.argsort(-scores)
        else:
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
        return scores[top].astype(np.float32), top.astype(np.int64)

    def size(self) -> int:
        return 0 if self._matrix is None else self._matrix.shape[0]


# ---------------------------------------------------------------------------
# FAISS — optional, graceful fallback
# ---------------------------------------------------------------------------
class FAISSIndex(SimilarityIndex):
    """
    FAISS IndexFlatIP wrapper.  Provides O(N) exact search but with
    highly optimised SIMD kernels — significantly faster than numpy
    for large candidate sets.
    """

    def __init__(self) -> None:
        self._index: Any = None
        self._size: int = 0

    def build(self, embeddings: np.ndarray) -> None:
        import faiss  # type: ignore

        d = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(d)  # inner product = cosine
        self._index.add(embeddings.astype(np.float32, copy=False))
        self._size = embeddings.shape[0]

    def search(self, query: np.ndarray, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        if self._index is None or self._size == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)
        q = query.astype(np.float32, copy=False).reshape(1, -1)
        scores, indices = self._index.search(q, min(k, self._size))  # type: ignore[union-attr]
        return scores[0].astype(np.float32), indices[0].astype(np.int64)

    def size(self) -> int:
        return self._size


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


def make_default_index() -> SimilarityIndex:
    """Return a FAISS index when available, otherwise a brute-force index."""
    if _faiss_available():
        logger.info("FAISS detected — using IndexFlatIP for similarity search")
        return FAISSIndex()
    logger.info("FAISS not installed — using numpy brute-force search")
    return BruteForceIndex()


# ---------------------------------------------------------------------------
# Match result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MatchResult:
    """A successful face match."""
    student: Dict[str, Any]     # candidate row from DB
    similarity: float           # cosine similarity (higher = better)
    index: int                  # position in the embedding cache

    @property
    def name(self) -> str:
        return self.student.get("cand_name", "unknown")

    @property
    def cand_id(self) -> int:
        return int(self.student["id"])


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------
class Matcher:
    """
    Wraps a ``SimilarityIndex`` + threshold.  ``find_best`` performs a
    single-query k=1 search; ``find_all`` batch-matches multiple queries.
    """

    def __init__(self, threshold: float) -> None:
        self._threshold = threshold

    def find_best(
        self,
        query: np.ndarray,
        index: SimilarityIndex,
        students: List[Dict[str, Any]],
    ) -> Optional[MatchResult]:
        """Return the best match for *query*, or ``None``."""
        scores, idxs = index.search(query, k=1)
        if idxs.size == 0 or int(idxs[0]) == -1 or float(scores[0]) < self._threshold:
            return None
        i = int(idxs[0])
        return MatchResult(student=students[i], similarity=float(scores[0]), index=i)

    def find_all(
        self,
        queries: np.ndarray,           # (M, 512)
        index: SimilarityIndex,
        students: List[Dict[str, Any]],
    ) -> List[Optional[MatchResult]]:
        """
        Batch-match *M* query embeddings.  Returns a list of length *M*
        where each element is a ``MatchResult`` or ``None``.
        """
        if queries.size == 0:
            return []
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)

        results: List[Optional[MatchResult]] = []
        for i in range(queries.shape[0]):
            results.append(self.find_best(queries[i], index, students))
        return results

    @property
    def threshold(self) -> float:
        return self._threshold
