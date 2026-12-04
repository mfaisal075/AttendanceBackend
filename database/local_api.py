"""
Local SQLite face-embedding store + Laravel REST API attendance client.

Used when ``STORAGE_MODE=local_api``:
  - Face embeddings are stored locally on the Python VPS in SQLite
    (no Remote MySQL or per-tenant ``face_encoding`` column needed).
  - Attendance is marked via ``POST {LARAVEL_ATTENDANCE_URL}`` with
    ``X-API-KEY: {FACE_BACKEND_API_KEY}``.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List

from config import FACE_BACKEND_API_KEY, LARAVEL_ATTENDANCE_URL, LOCAL_FACE_DB_PATH

logger = logging.getLogger(__name__)

_sqlite_lock = threading.Lock()
_schema_initialised = False


class PermanentAttendanceError(Exception):
    """Raised on non-retryable Laravel API errors (401, 403, 404, 422)."""


def _get_sqlite_conn() -> sqlite3.Connection:
    """Open a SQLite connection to ``LOCAL_FACE_DB_PATH`` and ensure schema exists."""
    global _schema_initialised
    db_path = os.path.abspath(LOCAL_FACE_DB_PATH)
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(db_path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if not _schema_initialised:
        with _sqlite_lock:
            if not _schema_initialised:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS face_embeddings (
                        tenant_db TEXT NOT NULL,
                        student_id INTEGER NOT NULL,
                        student_name TEXT NOT NULL DEFAULT '',
                        face_encoding TEXT NOT NULL,
                        updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                        PRIMARY KEY (tenant_db, student_id)
                    )
                    """
                )
                conn.commit()
                _schema_initialised = True
    return conn


def store_face_encoding_local(
    db_name: str,
    user_id: str,
    encoding_json: str,
    student_name: str = "",
) -> None:
    """Upsert a student's face embedding into the local SQLite store."""
    tenant = db_name.lower().strip()
    sid = int(user_id)
    with _sqlite_lock:
        conn = _get_sqlite_conn()
        try:
            conn.execute(
                """
                INSERT INTO face_embeddings (tenant_db, student_id, student_name, face_encoding, updated_at)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(tenant_db, student_id) DO UPDATE SET
                    student_name = CASE
                        WHEN excluded.student_name != '' THEN excluded.student_name
                        ELSE face_embeddings.student_name
                    END,
                    face_encoding = excluded.face_encoding,
                    updated_at = datetime('now')
                """,
                (tenant, sid, student_name.strip(), encoding_json),
            )
            conn.commit()
            logger.info(
                "Stored face encoding locally for student_id=%s in tenant=%s",
                sid, tenant,
            )
        finally:
            conn.close()


def fetch_registered_students_local(db_name: str) -> List[Dict[str, Any]]:
    """Return all registered students for *db_name* from local SQLite."""
    tenant = db_name.lower().strip()
    conn = _get_sqlite_conn()
    try:
        rows = conn.execute(
            """
            SELECT student_id, student_name, face_encoding
            FROM face_embeddings
            WHERE tenant_db = ?
            """,
            (tenant,),
        ).fetchall()
        students: List[Dict[str, Any]] = [
            {
                "id": int(r["student_id"]),
                "cand_user_id": "",
                "cand_bra_id": "",
                "cand_school_id": "",
                "cand_class_id": "",
                "cand_section_id": "",
                "cand_name": r["student_name"] or f"Student {r['student_id']}",
                "face_encoding": r["face_encoding"],
            }
            for r in rows
        ]
        logger.info(
            "Fetched %d registered students from local store for tenant=%s",
            len(students), tenant,
        )
        return students
    finally:
        conn.close()


def mark_attendance_via_api(db_name: str, student_id: int) -> str:
    """
    Call Laravel ``POST /api/face-attendance/mark`` to record attendance.

    Returns ``"marked"`` or ``"already_marked"``.
    Raises ``PermanentAttendanceError`` on 401/403/404/422 (do not retry).
    Raises ``RuntimeError`` on 500 or network errors (retryable).
    """
    if not FACE_BACKEND_API_KEY:
        raise PermanentAttendanceError(
            "FACE_BACKEND_API_KEY is not configured in .env"
        )

    payload = json.dumps(
        {
            "db_name": db_name,
            "student_id": int(student_id),
            "attendance_status": "Present",
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        LARAVEL_ATTENDANCE_URL,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-KEY": FACE_BACKEND_API_KEY,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body) if body else {}
            status = data.get("status", "marked")
            if status == "already_marked":
                logger.info(
                    "Laravel API: attendance already marked for student_id=%s in db=%s",
                    student_id, db_name,
                )
                return "already_marked"
            logger.info(
                "Laravel API: attendance marked for student_id=%s in db=%s (date=%s)",
                student_id, db_name, data.get("date", ""),
            )
            return "marked"
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        msg = f"Laravel API HTTP {exc.code}: {err_body}"
        if exc.code in (401, 403, 404, 422):
            raise PermanentAttendanceError(msg) from exc
        raise RuntimeError(msg) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Laravel API connection error: {exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"Laravel API unexpected error: {exc}") from exc
