"""Backward-compatible re-exports from database.repository."""

from database.repository import (  # noqa: F401
    PermanentAttendanceError,
    check_attendance_exists,
    fetch_registered_students,
    get_db_connection,
    insert_attendance,
    store_face_encoding,
)
