"""Utility helpers used across the project."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2


def setup_logging() -> None:
    """Configure basic logging for the application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def ensure_directories(paths: list[Path]) -> None:
    """Create directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def draw_bbox_with_label(
    frame,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
) -> None:
    """Draw a bounding box with a label on the frame."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        frame,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def draw_status_text(frame, text: str, y: int = 30) -> None:
    """Draw service text on the frame."""
    cv2.putText(
        frame,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def crop_face(frame, x1: int, y1: int, x2: int, y2: int, margin: int = 20):
    """Crop face region from frame with optional margin."""
    height, width = frame.shape[:2]

    x1m = max(0, x1 - margin)
    y1m = max(0, y1 - margin)
    x2m = min(width, x2 + margin)
    y2m = min(height, y2 + margin)

    return frame[y1m:y2m, x1m:x2m].copy()