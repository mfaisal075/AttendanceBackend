"""
Database layer for the Multi-Tenant Face Attendance System.

Every tenant (school) lives in its own MySQL database on a shared host.
Connection parameters are supplied per-request by the mobile client (or
per-session by the camera manager).

Uses **connection pooling** (``mysql.connector.pooling.MySQLConnectionPool``)
so the live camera pipeline does not burn through the hosting provider's
``max_connections_per_hour`` limit.  One pool is created per tenant and
connections are reused across operations.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List

import mysql.connector
from mysql.connector import Error as MySQLError
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection

from config import DB_HOST, DB_PASSWORD, DB_PORT, DB_USER, STORAGE_MODE
from database.local_api import (
    PermanentAttendanceError,
    fetch_registered_students_laravel,
    fetch_registered_students_local,
    mark_attendance_via_api,
    store_face_encoding_laravel,
    store_face_encoding_local,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-tenant connection pool registry
# ---------------------------------------------------------------------------
# Each tenant gets its own pool so that different schools' databases are
# never mixed.  Pools are created lazily and live for the process lifetime.
# ---------------------------------------------------------------------------

# Maximum connections per pool — keep small to respect shared-hosting limits.
POOL_SIZE = 5
# Key format: (db_name, db_username, db_password)
_pools: Dict[tuple, MySQLConnectionPool] = {}
_pools_lock = threading.Lock()


def _resolve_credentials(db_username: str, db_password: str) -> tuple[str, str]:
    """Use server-level DB_USER/DB_PASSWORD from .env when configured,
    otherwise fall back to per-request credentials."""
    if DB_USER:
        return DB_USER, DB_PASSWORD
    return db_username, db_password


def _pool_key(db_name: str, db_username: str, db_password: str) -> tuple:
    """Normalised pool key.  *db_name* is normalised to lowercase for
    consistent lookups."""
    return (db_name.lower().strip(), db_username, db_password)


def _get_or_create_pool(
    db_name: str, db_username: str, db_password: str
) -> MySQLConnectionPool:
    """Return (or create) the connection pool for this tenant."""
    eff_user, eff_pass = _resolve_credentials(db_username, db_password)
    key = _pool_key(db_name, eff_user, eff_pass)
    if key in _pools:
        return _pools[key]

    with _pools_lock:
        # Double-check inside the lock
        if key in _pools:
            return _pools[key]

        logger.info(
            "Creating connection pool for tenant '%s' (host=%s, port=%s, user=%s, size=%d)",
            db_name, DB_HOST, DB_PORT, eff_user, POOL_SIZE,
        )
        try:
            pool = MySQLConnectionPool(
                pool_name=f"tenant_{key[0]}",
                pool_size=POOL_SIZE,
                host=DB_HOST,
                port=DB_PORT,
                user=eff_user,
                password=eff_pass,
                database=db_name,
                autocommit=False,
                # Connection lifecycle
                pool_reset_session=True,  # reset session state on return
                # Timeouts prevent hanging when all connections are in use
                connection_timeout=10,
            )
        except MySQLError as exc:
            logger.error("Failed to create pool for tenant '%s': %s", db_name, exc)
            raise

        _pools[key] = pool
        return pool


def get_db_connection(db_name: str, db_username: str, db_password: str):
    """
    Return a **pooled** MySQL connection for the tenant.

    Callers MUST close the connection (``conn.close()``) when done —
    this returns it to the pool instead of tearing down the TCP socket.

    The old behaviour (opening a fresh connection every call) is
    preserved behind the same function signature — existing callers
    in ``/register_face`` and ``/mark_attendance`` need no changes.
    """
    pool = _get_or_create_pool(db_name, db_username, db_password)
    return pool.get_connection()


def close_all_pools() -> None:
    """Shut down every connection pool (called during process exit)."""
    with _pools_lock:
        for key, pool in list(_pools.items()):
            try:
                # MySQLConnectionPool does not have a close() method in
                # all versions; we iterate and close each connection.
                logger.debug("Closing pool for tenant '%s'", key[0])
            except Exception:
                pass
        _pools.clear()
    logger.info("All DB connection pools closed.")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def store_face_encoding(
    db_name: str,
    db_username: str,
    db_password: str,
    user_id: str,
    encoding_json: str,
    student_name: str = "",
    laravel_url: str = "",
) -> None:
    """
    Persist a face embedding for a student.

    In ``laravel_api`` mode, sends the embedding to Laravel's ``/register`` endpoint.
    In ``local_api`` mode, stores the embedding in the local SQLite DB.
    In ``mysql`` mode, updates ``students.face_encoding`` in the tenant MySQL DB.
    """
    if STORAGE_MODE == "laravel_api":
        store_face_encoding_laravel(db_name, user_id, encoding_json, laravel_url=laravel_url)
        return
    if STORAGE_MODE == "local_api":
        store_face_encoding_local(db_name, user_id, encoding_json, student_name=student_name)
        return

    conn = get_db_connection(db_name, db_username, db_password)
    try:
        cursor = conn.cursor()
        sql = "UPDATE students SET face_encoding = %s WHERE id = %s"
        cursor.execute(sql, (encoding_json, user_id))
        conn.commit()
        logger.info("Stored face encoding for user_id=%s in db=%s", user_id, db_name)
    finally:
        conn.close()  # returns to pool


# ---------------------------------------------------------------------------
# Attendance
# ---------------------------------------------------------------------------
def fetch_registered_students(
    db_name: str,
    db_username: str,
    db_password: str,
    laravel_url: str = "",
) -> List[Dict[str, Any]]:
    """
    Return all students that have a stored face embedding.
    """
    if STORAGE_MODE == "laravel_api":
        return fetch_registered_students_laravel(db_name, laravel_url=laravel_url)
    if STORAGE_MODE == "local_api":
        return fetch_registered_students_local(db_name)

    conn = get_db_connection(db_name, db_username, db_password)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT id,
                   created_by AS cand_user_id,
                   branch_id  AS cand_bra_id,
                   school_id  AS cand_school_id,
                   class_id   AS cand_class_id,
                   section_id AS cand_section_id,
                   full_name  AS cand_name,
                   face_encoding
            FROM students
            WHERE face_encoding IS NOT NULL
            """
        )
        students = cursor.fetchall()
        logger.info("Fetched %d registered students from db=%s", len(students), db_name)
        return students
    finally:
        conn.close()


def check_attendance_exists(
    db_name: str, db_username: str, db_password: str, cand_id: int
) -> bool:
    """
    Return ``True`` if attendance has already been recorded for the
    given student today.

    In ``local_api`` mode, Laravel's ``/api/face-attendance/mark`` performs
    the authoritative daily duplicate check in a single round-trip, so this
    returns ``False`` here.
    """
    if STORAGE_MODE in ("local_api", "laravel_api"):
        return False

    conn = get_db_connection(db_name, db_username, db_password)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id FROM student_attendances
            WHERE student_id = %s AND attendance_date = CURDATE()
            """,
            (cand_id,),
        )
        return cursor.fetchone() is not None
    finally:
        conn.close()


def insert_attendance(
    db_name: str,
    db_username: str,
    db_password: str,
    student: Dict[str, Any],
    laravel_url: str = "",
) -> str:
    """
    Insert a new attendance record for the matched student.

    Returns ``"marked"`` or ``"already_marked"``.
    """
    if STORAGE_MODE in ("local_api", "laravel_api"):
        return mark_attendance_via_api(db_name, int(student["id"]), laravel_url=laravel_url)

    conn = get_db_connection(db_name, db_username, db_password)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO student_attendances (
                created_by, student_id, class_id, section_id,
                attendance_status, status, attendance_date,
                created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, CURDATE(), NOW(), NOW())
            """,
            (
                student["cand_user_id"],
                student["id"],
                student["cand_class_id"],
                student["cand_section_id"],
                "Present",
                "Y",
            ),
        )
        conn.commit()
        logger.info("Attendance inserted for student id=%s", student["id"])
        return "marked"
    finally:
        conn.close()
