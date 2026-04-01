"""Face detector service based on OpenCV Haar Cascade."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class DetectedFace:
    """Detected face bounding box."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0


class FaceDetector:
    """Detect faces on frames using OpenCV Haar Cascade."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (60, 60),
    ) -> None:
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        cascade_path = self._prepare_cascade_file()
        self.detector = cv2.CascadeClassifier(str(cascade_path))

        if self.detector.empty():
            raise RuntimeError(
                f"Failed to load Haar Cascade face detector from: {cascade_path}"
            )

    def _prepare_cascade_file(self) -> Path:
        """Copy cascade XML to ASCII-only temp path for Windows/OpenCV."""
        project_root = Path(__file__).resolve().parent.parent.parent
        source_path = (
            project_root / "resources" / "cascades" / "haarcascade_frontalface_default.xml"
        )

        if not source_path.exists():
            raise FileNotFoundError(
                f"Cascade file not found: {source_path}"
            )

        temp_dir = Path(tempfile.gettempdir()) / "biometric_system_cascades"
        temp_dir.mkdir(parents=True, exist_ok=True)

        temp_path = temp_dir / "haarcascade_frontalface_default.xml"

        shutil.copyfile(source_path, temp_path)
        return temp_path

    def detect(self, frame) -> list[DetectedFace]:
        """Detect faces on a single frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )

        results: list[DetectedFace] = []
        for (x, y, w, h) in faces:
            results.append(
                DetectedFace(
                    x1=int(x),
                    y1=int(y),
                    x2=int(x + w),
                    y2=int(y + h),
                    confidence=1.0,
                )
            )

        return results