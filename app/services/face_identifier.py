"""Face identification service based on OpenCV LBPH recognizer."""

from __future__ import annotations

import logging
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from app.core.config import RECOGNITION_CONFIRM_FRAMES, UNKNOWN_LABEL
from app.core.config import FACES_DIR

logger = logging.getLogger(__name__)


class FaceIdentifier:
    """Identify registered persons using LBPH face recognizer."""

    def __init__(
        self,
        faces_dir: Path = FACES_DIR,
        image_size: tuple[int, int] = (200, 200),
        unknown_threshold: float = 70.0,
        confirm_frames: int = RECOGNITION_CONFIRM_FRAMES,
    ) -> None:
        self.faces_dir = faces_dir
        self.image_size = image_size
        self.unknown_threshold = unknown_threshold
        self.confirm_frames = confirm_frames

        self.label_to_name: dict[int, str] = {}
        self.name_to_label: dict[str, int] = {}

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.is_trained = False

        self.recent_predictions: deque[str] = deque(maxlen=self.confirm_frames)

    def _read_image_safe(self, image_path: Path) -> np.ndarray | None:
        """Read image safely even if path contains Cyrillic characters."""
        try:
            file_bytes = np.fromfile(str(image_path), dtype=np.uint8)
            if file_bytes.size == 0:
                return None

            image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            return image
        except Exception as error:
            logger.warning("Failed to read image %s: %s", image_path, error)
            return None

    def train(self) -> None:
        """Train recognizer from saved face images."""
        images: list[np.ndarray] = []
        labels: list[int] = []

        self.label_to_name.clear()
        self.name_to_label.clear()
        self.recent_predictions.clear()

        if not self.faces_dir.exists():
            logger.warning("Faces directory does not exist: %s", self.faces_dir)
            self.is_trained = False
            return

        person_dirs = [path for path in self.faces_dir.iterdir() if path.is_dir()]
        person_dirs.sort(key=lambda path: path.name.lower())

        current_label = 0

        for person_dir in person_dirs:
            person_name = person_dir.name
            image_files = sorted(person_dir.glob("*.jpg"))

            if not image_files:
                continue

            added_images_for_person = 0

            for image_path in image_files:
                image = self._read_image_safe(image_path)
                if image is None:
                    logger.warning("Failed to read image: %s", image_path)
                    continue

                image = cv2.resize(image, self.image_size)
                images.append(image)
                labels.append(current_label)
                added_images_for_person += 1

            if added_images_for_person > 0:
                self.label_to_name[current_label] = person_name
                self.name_to_label[person_name] = current_label
                current_label += 1

        if not images:
            logger.warning("No training images found")
            self.is_trained = False
            return

        self.recognizer.train(images, np.array(labels))
        self.is_trained = True

        logger.info(
            "Face recognizer trained: persons=%s, images=%s",
            len(self.label_to_name),
            len(images),
        )

    def identify(self, face_image) -> tuple[str, float]:
        """Identify person from cropped face image."""
        if not self.is_trained:
            return UNKNOWN_LABEL, 999.0

        if face_image is None or face_image.size == 0:
            return UNKNOWN_LABEL, 999.0

        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, self.image_size)

        predicted_label, confidence = self.recognizer.predict(gray)

        if confidence > self.unknown_threshold:
            return UNKNOWN_LABEL, float(confidence)

        person_name = self.label_to_name.get(predicted_label, UNKNOWN_LABEL)
        return person_name, float(confidence)

    def get_stable_identity(self, person_name: str) -> str:
        """Return stable identity confirmed over several frames."""
        self.recent_predictions.append(person_name)

        if len(self.recent_predictions) < self.confirm_frames:
            return UNKNOWN_LABEL

        counter = Counter(self.recent_predictions)
        most_common_name, count = counter.most_common(1)[0]

        if count == self.confirm_frames and most_common_name != UNKNOWN_LABEL:
            return most_common_name

        return UNKNOWN_LABEL