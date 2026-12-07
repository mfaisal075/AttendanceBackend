"""
Local SQLite face-embedding store + Laravel REST API attendance client.

Used when ``STORAGE_MODE=local_api``:
  - Face embeddings are stored locally on the Python VPS in SQLite
    (no Remote MySQL or per-tenant ``face_encoding`` column needed).
  - Attendance is marked via ``POST {LARAVEL_ATTENDANCE_URL}`` with
    ``X-API-KEY: {FACE_BACKEND_API_KEY}``.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Tuple

from config import (
    FACE_BACKEND_API_KEY,
    LARAVEL_ATTENDANCE_URL,
    LARAVEL_REGISTER_URL,
    LARAVEL_STUDENTS_URL,
    LOCAL_FACE_DB_PATH,
)

logger = logging.getLogger(__name__)

_sqlite_lock = threading.RLock()
_schema_initialised = False


class PermanentAttendanceError(Exception):
    """Raised on non-retryable Laravel API errors (401, 403, 404, 422)."""


def _resolve_laravel_endpoints(laravel_url: str = "") -> Tuple[str, str, str]:
    """
    Return ``(register_url, students_url, mark_url)``.

    If *laravel_url* (e.g. ``https://live.capobrain.com`` or
    ``http://192.168.1.7:8000``) is supplied by the client, validate it
    against SSRF targets and derive the 3 endpoints on that host.
    Otherwise fall back to the URLs configured in ``.env``.
    """
    raw = (laravel_url or "").strip().rstrip("/")
    if not raw:
        return LARAVEL_REGISTER_URL, LARAVEL_STUDENTS_URL, LARAVEL_ATTENDANCE_URL

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid laravel_url scheme or hostname.")

    host = parsed.hostname.strip().lower()
    if host in ("localhost", "ip6-localhost", "ip6-loopback"):
        raise ValueError("Loopback laravel_url is not allowed.")

    try:
        addrs = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
            addrs = [ipaddress.ip_address(info[4][0]) for info in infos]
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve laravel_url host '{host}'.") from exc

    for addr in addrs:
        if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
            raise ValueError(f"Restricted laravel_url address ({addr}).")

    base = f"{parsed.scheme}://{parsed.netloc}"
    return (
        f"{base}/api/face-attendance/register",
        f"{base}/api/face-attendance/students",
        f"{base}/api/face-attendance/mark",
    )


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


def mark_attendance_via_api(
    db_name: str, student_id: int, laravel_url: str = ""
) -> str:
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

    _, _, mark_url = _resolve_laravel_endpoints(laravel_url)

    payload = json.dumps(
        {
            "db_name": db_name,
            "student_id": int(student_id),
            "attendance_status": "Present",
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        mark_url,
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


def store_face_encoding_laravel(
    db_name: str,
    user_id: str,
    encoding_json: str,
    laravel_url: str = "",
) -> None:
    """Persist a student's face embedding via Laravel ``POST /api/face-attendance/register``."""
    if not FACE_BACKEND_API_KEY:
        raise RuntimeError("FACE_BACKEND_API_KEY is not configured in .env")

    register_url, _, _ = _resolve_laravel_endpoints(laravel_url)

    payload = json.dumps(
        {
            "db_name": db_name,
            "student_id": int(user_id),
            "face_encoding": encoding_json,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        register_url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-KEY": FACE_BACKEND_API_KEY,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
            logger.info(
                "Laravel API: stored face encoding for student_id=%s in db=%s",
                user_id, db_name,
            )
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Laravel register API HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Laravel register API connection error: {exc.reason}") from exc


def fetch_registered_students_laravel(
    db_name: str, laravel_url: str = ""
) -> List[Dict[str, Any]]:
    """Fetch registered students + face encodings via Laravel ``GET /api/face-attendance/students``."""
    if not FACE_BACKEND_API_KEY:
        raise RuntimeError("FACE_BACKEND_API_KEY is not configured in .env")

    _, students_url, _ = _resolve_laravel_endpoints(laravel_url)
    query = urllib.parse.urlencode({"db_name": db_name})
    url = f"{students_url}?{query}"

    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Accept": "application/json",
            "X-API-KEY": FACE_BACKEND_API_KEY,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Laravel students API HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Laravel students API connection error: {exc.reason}") from exc

    raw_students = data.get("students") or []
    students: List[Dict[str, Any]] = []
    for s in raw_students:
        enc = s.get("face_encoding")
        if not enc:
            continue
        students.append(
            {
                "id": int(s["id"]),
                "cand_user_id": s.get("created_by") if s.get("created_by") is not None else s.get("cand_user_id", ""),
                "cand_bra_id": s.get("branch_id") if s.get("branch_id") is not None else s.get("cand_bra_id", ""),
                "cand_school_id": s.get("school_id") if s.get("school_id") is not None else s.get("cand_school_id", ""),
                "cand_class_id": s.get("class_id") if s.get("class_id") is not None else s.get("cand_class_id", ""),
                "cand_section_id": s.get("section_id") if s.get("section_id") is not None else s.get("cand_section_id", ""),
                "cand_name": s.get("full_name") or s.get("name") or s.get("cand_name") or f"Student {s['id']}",
                "face_encoding": enc,
            }
        )

    logger.info(
        "Laravel API: fetched %d registered students for db=%s",
        len(students), db_name,
    )
    return students
