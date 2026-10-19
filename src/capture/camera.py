"""
Camera module for SignBridge.
Provides a robust webcam capture pipeline with macOS AVFoundation support.
"""

import sys
import time
from typing import Optional, Tuple
import cv2
import numpy as np


class VideoCamera:
    """Manages webcam capture, frame retrieval, and device cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        backend: Optional[str] = "AVFOUNDATION",
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.backend = backend
        self.cap: Optional[cv2.VideoCapture] = None

        self._frame_count = 0
        self._start_time = time.time()
        self._current_fps = 0.0

    def start(self) -> bool:
        """Initializes and opens the camera stream."""
        # Ensure any previous instance is cleanly released
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # On macOS, standard index 0 automatically delegates to AVFoundation safely
        self.cap = cv2.VideoCapture(self.camera_index)

        # Allow macOS camera hardware warmup (up to 1.5s)
        for _ in range(15):
            if self.cap.isOpened():
                break
            time.sleep(0.1)

        if not self.cap.isOpened():
            return False

        # Configure camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        # Minimize buffer latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._frame_count = 0
        self._start_time = time.time()
        return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Reads a single frame from the camera.
        Returns:
            Tuple of (success_flag, frame_bgr_array).
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        self._frame_count += 1
        elapsed = time.time() - self._start_time
        if elapsed >= 1.0:
            self._current_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._start_time = time.time()

        return True, frame

    @property
    def fps(self) -> float:
        """Returns the current measured frames per second."""
        return self._current_fps

    def is_opened(self) -> bool:
        """Checks if the camera device is actively opened."""
        return self.cap is not None and self.cap.isOpened()

    def release(self) -> None:
        """Releases the camera device."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
