"""
Capture thread — continuously reads frames from a ``CameraSource``
and publishes them into a ``FrameSlot``.

Includes automatic reconnection with exponential backoff when the
stream drops (e.g. camera unplugged or network glitch).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from camera.frameslot import FrameSlot
from camera.source import CameraSource
from config import (
    CAMERA_FRAME_HEIGHT,
    CAMERA_FRAME_WIDTH,
    CAMERA_TARGET_FPS,
    RECONNECT_BACKOFF_MAX,
    RECONNECT_BACKOFF_MIN,
    RECONNECT_READ_STREAK,
)

logger = logging.getLogger(__name__)


class CaptureThread(threading.Thread):
    """
    Reads frames from ``cv2.VideoCapture`` in a dedicated thread.

    Publish cadence is throttled to ~``CAMERA_TARGET_FPS`` via a simple
    sleep between reads.  When the stream breaks (``read()`` returns
    ``False``) for ``RECONNECT_READ_STREAK`` consecutive attempts, the
    ``VideoCapture`` is released and re-opened with exponential backoff.
    """

    def __init__(
        self,
        source: CameraSource,
        slot: FrameSlot,
        target_fps: int = CAMERA_TARGET_FPS,
        frame_width: int = CAMERA_FRAME_WIDTH,
        frame_height: int = CAMERA_FRAME_HEIGHT,
        reconnect_backoff_min: float = RECONNECT_BACKOFF_MIN,
        reconnect_backoff_max: float = RECONNECT_BACKOFF_MAX,
        read_streak_threshold: int = RECONNECT_READ_STREAK,
    ) -> None:
        super().__init__(daemon=True, name=f"capture-{source.kind}")
        self._source = source
        self._slot = slot
        self._target_fps = target_fps
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._backoff_min = reconnect_backoff_min
        self._backoff_max = reconnect_backoff_max
        self._read_streak = read_streak_threshold
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Main capture loop — blocks until ``stop()`` is called."""
        self._cap = self._open_capture()
        if self._cap is None:
            logger.error("CaptureThread: could not open '%s'", self._source.raw)
            return

        frame_interval = 1.0 / max(1, self._target_fps)
        last_frame_time = 0.0
        missed_streak = 0

        while not self._stop_event.is_set():
            # Throttle to target FPS
            elapsed = time.monotonic() - last_frame_time
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

            ok, frame = self._cap.read()
            last_frame_time = time.monotonic()

            if not ok or frame is None:
                missed_streak += 1
                if missed_streak >= self._read_streak:
                    logger.warning(
                        "CaptureThread: %d consecutive failed reads — reconnecting …",
                        missed_streak,
                    )
                    self._reconnect()
                    missed_streak = 0
                continue

            missed_streak = 0
            # Optionally resize on capture for consistent frame dimensions
            h, w = frame.shape[:2]
            if w != self._frame_width or h != self._frame_height:
                frame = cv2.resize(
                    frame, (self._frame_width, self._frame_height),
                    interpolation=cv2.INTER_AREA,
                )
            self._slot.publish(frame)

        self._release()

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the capture loop to exit and join the thread."""
        self._stop_event.set()
        self.join(timeout=timeout)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Open the VideoCapture for our source."""
        uri = self._source.uri
        if self._source.kind == "usb":
            cap = cv2.VideoCapture(int(uri))
        else:
            cap = cv2.VideoCapture(str(uri))

        if not cap.isOpened():
            cap.release()
            return None

        # Set desired resolution (best-effort; the camera may override)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._frame_height)
        logger.info(
            "CaptureThread: opened '%s' (%s) @ %dx%d",
            self._source.raw, self._source.kind,
            self._frame_width, self._frame_height,
        )
        return cap

    def _reconnect(self) -> None:
        """Release + re-open with exponential backoff."""
        self._release()
        backoff = self._backoff_min
        while not self._stop_event.is_set():
            logger.info("CaptureThread: reconnecting in %.1f s …", backoff)
            time.sleep(backoff)
            cap = self._open_capture()
            if cap is not None:
                self._cap = cap
                logger.info("CaptureThread: reconnected successfully")
                return
            backoff = min(backoff * 2, self._backoff_max)

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
