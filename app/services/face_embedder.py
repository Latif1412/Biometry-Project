"""Face embedding service placeholder."""

from __future__ import annotations

import numpy as np


class FaceEmbedder:
    """Placeholder service for converting a face image into an embedding."""

    def get_embedding(self, face_image) -> np.ndarray:
        """Generate face embedding.

        Args:
            face_image: Cropped face image.

        Returns:
            Dummy embedding vector for now.
        """
        return np.zeros(128, dtype=np.float32)