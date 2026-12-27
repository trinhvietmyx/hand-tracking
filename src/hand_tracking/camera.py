"""OpenCV camera lifetime, monotonic timestamps and a single mirror transform."""

from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic_ns

import cv2
import numpy as np

from .config import ProjectConfig


class CameraError(RuntimeError):
    """Camera could not be opened or stopped supplying valid frames."""


@dataclass(frozen=True)
class CameraFrame:
    timestamp_ms: int
    image: np.ndarray


class Camera:
    def __init__(self, config: ProjectConfig, *, prefetch: bool = False):
        self.config = config
        self._prefetch = prefetch
        self._reader = None
        self._ready = Condition()
        self._latest = None
        self._error = None
        self._stopping = False
        self._capture = None
        self._last_timestamp = -1

    def __enter__(self):
        self._capture = cv2.VideoCapture(self.config.camera_index)
        if not self._capture.isOpened():
            self.close()
            raise CameraError(
                f"Cannot open camera {self.config.camera_index}. "
                "Check the camera index, Windows camera permissions or other apps using it."
            )
        try:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        except Exception:
            self.close()
            raise
        return self

    def read(self) -> CameraFrame:
        if not self._prefetch:
            return self._read_frame()
        if self._reader is None:
            first = self._read_frame()
            self._stopping = False
            self._reader = Thread(target=self._capture_latest, name="camera")
            self._reader.start()
            return first
        with self._ready:
            self._ready.wait_for(lambda: self._latest is not None or self._error is not None or self._stopping)
            if self._latest is not None:
                frame, self._latest = self._latest, None
                return frame
            if self._error is not None:
                raise self._error
            raise CameraError("Camera is not open.")

    def _capture_latest(self) -> None:
        # Drain the backend even during slow inference. Only live preview
        # may skip frames; collection and replay use synchronous reads.
        try:
            while True:
                frame = self._read_frame()
                with self._ready:
                    if self._stopping:
                        return
                    self._latest = frame
                    self._ready.notify()
        except Exception as error:
            with self._ready:
                self._error = error
                self._ready.notify()

    def _read_frame(self) -> CameraFrame:
        if self._capture is None:
            raise CameraError("Camera is not open.")
        success, image = self._capture.read()
        if not success or image is None or image.ndim != 3 or image.shape[2] != 3:
            raise CameraError("Camera stopped supplying valid BGR frames.")
        if self.config.mirror:
            image = cv2.flip(image, 1)
        timestamp = max(monotonic_ns() // 1_000_000, self._last_timestamp + 1)
        self._last_timestamp = timestamp
        return CameraFrame(timestamp, image)

    def close(self) -> None:
        if self._reader is not None:
            with self._ready:
                self._stopping = True
                self._ready.notify_all()
            self._reader.join()
            self._reader = self._latest = self._error = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __exit__(self, exc_type, exc, traceback):
        self.close()
