"""
Camera source abstraction.

Supports three input types:

* ``usb``  — built-in / USB webcam (``cv2.VideoCapture(0)``, ``(1)``, …)
* ``ip``   — Android IP Webcam app streaming MJPG over HTTP
* ``rtsp`` — RTSP IP camera stream
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Union
from urllib.parse import urlparse


@dataclass(frozen=True)
class CameraSource:
    """Resolved camera descriptor returned by ``parse_camera_source()``."""

    raw: str                # original input string (e.g. "0", "rtsp://…")
    kind: str               # "usb" | "ip" | "rtsp"
    uri: Union[int, str]    # device index (int) for USB, URL (str) for IP/RTSP


def _validate_network_camera_url(raw: str) -> None:
    """Block loopback, link-local / cloud metadata, and unspecified targets (SSRF guard)."""
    parsed = urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Camera URL must include a valid hostname or IP.")
    if host in ("localhost", "ip6-localhost", "ip6-loopback"):
        raise ValueError("Loopback camera URLs are not allowed.")

    try:
        ip = ipaddress.ip_address(host)
        addrs = [ip]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
            addrs = [ipaddress.ip_address(info[4][0]) for info in infos]
        except socket.gaierror:
            # Hostname could not be resolved locally; reject rather than guessing
            raise ValueError(f"Camera hostname '{host}' could not be resolved.")

    for addr in addrs:
        if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
            raise ValueError(
                f"Camera host '{host}' resolves to a restricted address ({addr})."
            )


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
        _validate_network_camera_url(raw)
        return CameraSource(raw=raw, kind="rtsp", uri=raw)

    # IP (HTTP/HTTPS MJPG stream)
    if raw.startswith("http://") or raw.startswith("https://"):
        _validate_network_camera_url(raw)
        return CameraSource(raw=raw, kind="ip", uri=raw)

    raise ValueError(
        f"Unrecognised camera source: '{raw}'.  "
        "Expected a device index (e.g. '0'), an HTTP URL, or an RTSP URL."
    )
