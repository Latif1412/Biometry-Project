"""Project data schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass
class FaceRecord:
    """Represents a registered person in the biometric system."""

    person_id: str
    person_name: str
    embedding_path: str


@dataclass
class AccessEvent:
    """Represents one identification/authentication event."""

    timestamp: str
    person_name: str
    decision: str
    confidence: float
    camera_index: int
    reason: str

    @classmethod
    def create(
        cls,
        person_name: str,
        decision: str,
        confidence: float,
        camera_index: int,
        reason: str,
    ) -> "AccessEvent":
        return cls(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            person_name=person_name,
            decision=decision,
            confidence=confidence,
            camera_index=camera_index,
            reason=reason,
        )

    def to_dict(self) -> dict:
        """Convert event to dictionary."""
        return asdict(self)


@dataclass
class UserRecord:
    """Represents one user stored in SQLite."""

    id: int | None
    name: str
    role: str
    is_active: bool
    access_level: str
    created_at: str | None = None