"""Application entry point for real-time camera stream."""

from __future__ import annotations

import logging
import time
import tkinter as tk
from tkinter import simpledialog

import cv2

from app.core.config import (
    CAMERA_INDEX,
    DB_DIR,
    EMBEDDINGS_DIR,
    FACES_DIR,
    LOGS_DIR,
    RECOGNITION_EVENT_COOLDOWN_SECONDS,
    UNKNOWN_LABEL,
    WINDOW_NAME,
)
from app.core.utils import (
    crop_face,
    draw_bbox_with_label,
    draw_status_text,
    ensure_directories,
    setup_logging,
)
from app.models.schemas import AccessEvent
from app.services.camera_service import CameraService
from app.services.face_detector import FaceDetector
from app.services.face_identifier import FaceIdentifier
from app.services.liveness_service import LivenessService
from app.services.storage_service import StorageService

logger = logging.getLogger(__name__)


def ask_person_name() -> str:
    """Open a dialog window and ask for user name."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    person_name = simpledialog.askstring(
        "Регистрация лица",
        "Введите имя пользователя:",
        parent=root,
    )

    root.destroy()
    return person_name.strip() if person_name else ""


def register_face(frame, face, storage: StorageService, identifier: FaceIdentifier) -> None:
    """Register currently detected face and save user to SQLite."""
    person_name = ask_person_name()

    if not person_name:
        logger.warning("Регистрация отменена: пустое имя")
        return

    face_image = crop_face(
        frame=frame,
        x1=face.x1,
        y1=face.y1,
        x2=face.x2,
        y2=face.y2,
        margin=20,
    )

    saved_path = storage.save_face_image(person_name, face_image)
    logger.info("Лицо сохранено: %s", saved_path)

    storage.add_or_update_user(
        name=person_name,
        role="employee",
        is_active=True,
        access_level="standard",
    )
    logger.info("Пользователь добавлен или обновлен в БД: %s", person_name)

    identifier.train()


def make_access_decision(
    person_name: str,
    storage: StorageService,
    is_live: bool,
) -> tuple[str, str]:
    """Return access decision and reason."""
    if person_name == UNKNOWN_LABEL:
        return "DENY", "Unknown person"

    if not is_live:
        return "DENY", "PHOTO SPOOF SUSPECTED"

    user = storage.get_user_by_name(person_name)
    if user is None:
        return "DENY", "User not found in database"

    if not user.is_active:
        return "DENY", "User is inactive"

    if user.role == "blocked":
        return "DENY", "Blocked role"

    if user.access_level not in {"standard", "admin"}:
        return "DENY", "Invalid access level"

    return "ALLOW", f"Role={user.role}, access={user.access_level}"


def run_camera_stream() -> int:
    """Start camera stream, register faces, identify them, and log events."""
    camera = CameraService()
    detector = FaceDetector()
    storage = StorageService()
    identifier = FaceIdentifier()
    liveness = LivenessService()

    last_event_key: tuple[str, str] | None = None
    last_event_time: float = 0.0

    try:
        identifier.train()
        camera.start()

        while True:
            frame = camera.read_frame()
            faces = detector.detect(frame)

            stable_identity = UNKNOWN_LABEL
            display_confidence = 999.0
            decision = "DENY"
            reason = "No face"
            liveness_status = "No liveness check"

            if faces:
                main_face = faces[0]

                face_image = crop_face(
                    frame=frame,
                    x1=main_face.x1,
                    y1=main_face.y1,
                    x2=main_face.x2,
                    y2=main_face.y2,
                    margin=20,
                )

                predicted_name, confidence = identifier.identify(face_image)
                stable_identity = identifier.get_stable_identity(predicted_name)

                liveness_result = liveness.process(
                    frame_width=frame.shape[1],
                    face_x1=main_face.x1,
                    face_x2=main_face.x2,
                )
                liveness_status = liveness_result.status_text

                decision, reason = make_access_decision(
                    stable_identity,
                    storage,
                    liveness_result.is_live,
                )
                display_confidence = confidence

                label = f"{stable_identity} | {decision} | {display_confidence:.1f}"

                draw_bbox_with_label(
                    frame=frame,
                    x1=main_face.x1,
                    y1=main_face.y1,
                    x2=main_face.x2,
                    y2=main_face.y2,
                    label=label,
                )

                current_event_key = (stable_identity, decision)
                current_time = time.time()

                should_log = (
                    stable_identity != UNKNOWN_LABEL
                    and (
                        last_event_key != current_event_key
                        or current_time - last_event_time >= RECOGNITION_EVENT_COOLDOWN_SECONDS
                    )
                )

                if should_log:
                    event = AccessEvent.create(
                        person_name=stable_identity,
                        decision=decision,
                        confidence=display_confidence,
                        camera_index=CAMERA_INDEX,
                        reason=reason,
                    )
                    storage.append_access_event(event)
                    logger.info(
                        "Access event logged: person=%s, decision=%s, confidence=%.2f, reason=%s",
                        stable_identity,
                        decision,
                        display_confidence,
                        reason,
                    )
                    last_event_key = current_event_key
                    last_event_time = current_time
            else:
                liveness.reset()

            draw_status_text(frame, f"Faces detected: {len(faces)}", y=30)
            draw_status_text(frame, f"Identity: {stable_identity}", y=60)
            draw_status_text(frame, f"Decision: {decision}", y=90)
            draw_status_text(frame, f"Reason: {reason}", y=120)
            draw_status_text(frame, f"Liveness: {liveness_status}", y=150)
            draw_status_text(frame, "Challenge: center -> left -> right", y=180)
            draw_status_text(frame, "Keys: q - quit | r - register face | t - retrain", y=210)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                logger.info("Exit requested by user")
                break

            if key == ord("r"):
                if not faces:
                    logger.warning("Нет лица в кадре для регистрации")
                    continue

                if len(faces) > 1:
                    logger.warning("В кадре несколько лиц. Оставь одно лицо для регистрации")
                    continue

                register_face(frame, faces[0], storage, identifier)

            if key == ord("t"):
                identifier.train()
                liveness.reset()
                logger.info("Переобучение модели завершено")

        return 0

    except Exception as error:
        logger.exception("Application error: %s", error)
        return 1

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    setup_logging()
    ensure_directories([FACES_DIR, EMBEDDINGS_DIR, LOGS_DIR, DB_DIR])
    raise SystemExit(run_camera_stream())