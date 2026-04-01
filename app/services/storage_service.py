"""Storage service for saving faces, logs, and SQLite users."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from app.core.config import DATABASE_PATH, EVENTS_LOG_PATH, FACES_DIR
from app.models.schemas import AccessEvent, UserRecord


class StorageService:
    """Service for saving face images, access logs, and user records."""

    def __init__(
        self,
        faces_dir: Path = FACES_DIR,
        events_log_path: Path = EVENTS_LOG_PATH,
        database_path: Path = DATABASE_PATH,
    ) -> None:
        self.faces_dir = faces_dir
        self.events_log_path = events_log_path
        self.database_path = database_path

        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.events_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_database()

    def _init_database(self) -> None:
        """Create required SQLite tables."""
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL DEFAULT 'employee',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    access_level TEXT NOT NULL DEFAULT 'standard',
                    created_at TEXT NOT NULL
                )
                """
            )

            connection.commit()

    def save_face_image(self, person_name: str, face_image) -> Path:
        """Save cropped face image for a given person."""
        safe_name = self._make_safe_name(person_name)
        person_dir = self.faces_dir / safe_name
        person_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = person_dir / f"{safe_name}_{timestamp}.jpg"

        if face_image is None or face_image.size == 0:
            raise RuntimeError("Face image is empty and cannot be saved")

        success, buffer = cv2.imencode(".jpg", face_image)
        if not success:
            raise RuntimeError("Failed to encode face image to JPEG")

        file_path.write_bytes(buffer.tobytes())
        return file_path

    def append_access_event(self, event: AccessEvent) -> None:
        """Append one access event to JSON log."""
        events = self.load_access_events()
        events.append(event.to_dict())

        with self.events_log_path.open("w", encoding="utf-8") as file:
            json.dump(events, file, ensure_ascii=False, indent=4)

    def load_access_events(self) -> list[dict[str, Any]]:
        """Load all access events from JSON log."""
        if not self.events_log_path.exists():
            return []

        with self.events_log_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def add_or_update_user(
        self,
        name: str,
        role: str = "employee",
        is_active: bool = True,
        access_level: str = "standard",
    ) -> None:
        """Insert new user or update existing one."""
        created_at = datetime.now().isoformat(timespec="seconds")

        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.cursor()

            cursor.execute(
                "SELECT id FROM users WHERE name = ?",
                (name,),
            )
            existing = cursor.fetchone()

            if existing:
                cursor.execute(
                    """
                    UPDATE users
                    SET role = ?, is_active = ?, access_level = ?
                    WHERE name = ?
                    """,
                    (role, int(is_active), access_level, name),
                )
            else:
                cursor.execute(
                    """
                    INSERT INTO users (name, role, is_active, access_level, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, role, int(is_active), access_level, created_at),
                )

            connection.commit()

    def get_user_by_name(self, name: str) -> UserRecord | None:
        """Get one user by name."""
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.cursor()

            cursor.execute(
                """
                SELECT id, name, role, is_active, access_level, created_at
                FROM users
                WHERE name = ?
                """,
                (name,),
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return UserRecord(
            id=row[0],
            name=row[1],
            role=row[2],
            is_active=bool(row[3]),
            access_level=row[4],
            created_at=row[5],
        )

    def list_users(self) -> list[UserRecord]:
        """Return all users from database."""
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.cursor()

            cursor.execute(
                """
                SELECT id, name, role, is_active, access_level, created_at
                FROM users
                ORDER BY name
                """
            )
            rows = cursor.fetchall()

        return [
            UserRecord(
                id=row[0],
                name=row[1],
                role=row[2],
                is_active=bool(row[3]),
                access_level=row[4],
                created_at=row[5],
            )
            for row in rows
        ]

    @staticmethod
    def _make_safe_name(name: str) -> str:
        """Convert user name to safe folder name."""
        cleaned = name.strip().replace(" ", "_")
        return "".join(ch for ch in cleaned if ch.isalnum() or ch in ("_", "-"))