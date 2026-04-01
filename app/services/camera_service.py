"""Camera service for real-time video capture."""

from __future__ import annotations

import logging

import cv2

from app.core.config import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH

logger = logging.getLogger(__name__)


class CameraService:
    """Service class for working with a webcam via OpenCV."""

    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        frame_width: int = FRAME_WIDTH,
        frame_height: int = FRAME_HEIGHT,
    ) -> None:
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.capture: cv2.VideoCapture | None = None

    def start(self) -> None:
        """Open the camera and configure frame size.

        Raises:
            RuntimeError: If the camera cannot be opened.
        """
        self.capture = cv2.VideoCapture(self.camera_index)

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Failed to open camera with index {self.camera_index}"
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        logger.info(
            "Camera started: index=%s, width=%s, height=%s",
            self.camera_index,
            self.frame_width,
            self.frame_height,
        )

    def read_frame(self):
        """Read one frame from the camera.

        Returns:
            Captured frame.

        Raises:
            RuntimeError: If camera is not started or frame could not be read.
        """
        if self.capture is None:
            raise RuntimeError("Camera is not started")

        success, frame = self.capture.read()
        if not success or frame is None:
            raise RuntimeError("Failed to read frame from camera")

        return frame

    def release(self) -> None:
        """Release camera resource safely."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            logger.info("Camera released")