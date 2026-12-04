"""
Camera source abstraction.

Supports three input types:

* ``usb``  — built-in / USB webcam (``cv2.VideoCapture(0)``, ``(1)``, …)
* ``ip``   — Android IP Webcam app streaming MJPG over HTTP
* ``rtsp`` — RTSP IP camera stream
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class CameraSource:
    """Resolved camera descriptor returned by ``parse_camera_source()``."""

    raw: str                # original input string (e.g. "0", "rtsp://…")
    kind: str               # "usb" | "ip" | "rtsp"
    uri: Union[int, str]    # device index (int) for USB, URL (str) for IP/RTSP


def parse_camera_source(raw: str) -> CameraSource:
    """
    Parse a camera spec string into a ``CameraSource``.

    =============  ========================
    Input          Interpretation
    =============  ========================
    ``"0"``        USB webcam device 0
    ``"http://…"`` IP camera (MJPG stream)
    ``"https://…"`` IP camera (MJPG stream)
    ``"rtsp://…"`` RTSP IP camera
    =============  ========================
    """
    raw = raw.strip()

    # USB: a plain integer or "usb:N"
    if raw.startswith("usb:"):
        raw = raw[4:]
    try:
        idx = int(raw)
        return CameraSource(raw=str(idx), kind="usb", uri=idx)
    except ValueError:
        pass

    # RTSP
    if raw.startswith("rtsp://"):
        return CameraSource(raw=raw, kind="rtsp", uri=raw)

    # IP (HTTP/HTTPS MJPG stream)
    if raw.startswith("http://") or raw.startswith("https://"):
        return CameraSource(raw=raw, kind="ip", uri=raw)

    raise ValueError(
        f"Unrecognised camera source: '{raw}'.  "
        "Expected a device index (e.g. '0'), an HTTP URL, or an RTSP URL."
    )
