"""Simple OpenCV-only liveness detection using head movement challenge."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LivenessResult:
    """Result of liveness verification."""
    is_live: bool
    status_text: str
    look_center_done: bool
    turn_left_done: bool
    turn_right_done: bool


class LivenessService:
    """Simple liveness challenge based on relative face position changes.

    Flow:
    1. Look straight
    2. Turn head left
    3. Turn head right

    This is a lightweight MVP that helps reject static photo spoofing,
    but it is not strong protection against replay/video attacks.
    """

    def __init__(
        self,
        center_tolerance: float = 0.06,
        turn_threshold: float = 0.12,
    ) -> None:
        self.center_tolerance = center_tolerance
        self.turn_threshold = turn_threshold
        self.reset()

    def reset(self) -> None:
        """Reset liveness state."""
        self.look_center_done = False
        self.turn_left_done = False
        self.turn_right_done = False
        self.base_center_x: float | None = None
        self.last_offset: float = 0.0

    def process(self, frame_width: int, face_x1: int, face_x2: int) -> LivenessResult:
        """Process current detected face position.

        Args:
            frame_width: Width of full frame.
            face_x1: Left face bbox coordinate.
            face_x2: Right face bbox coordinate.

        Returns:
            LivenessResult with current challenge state.
        """
        face_center_x = (face_x1 + face_x2) / 2.0
        normalized_center = face_center_x / max(frame_width, 1)

        if self.base_center_x is None:
            self.base_center_x = normalized_center

        offset = normalized_center - self.base_center_x
        self.last_offset = offset

        # Step 1: face roughly centered
        if not self.look_center_done:
            if abs(offset) <= self.center_tolerance:
                self.look_center_done = True

        # Step 2: move head left
        elif not self.turn_left_done:
            if offset <= -self.turn_threshold:
                self.turn_left_done = True

        # Step 3: move head right
        elif not self.turn_right_done:
            if offset >= self.turn_threshold:
                self.turn_right_done = True

        is_live = self.look_center_done and self.turn_left_done and self.turn_right_done

        if is_live:
            status_text = "Liveness passed"
        elif not self.look_center_done:
            status_text = "Look straight at camera"
        elif not self.turn_left_done:
            status_text = "Turn head LEFT"
        else:
            status_text = "Turn head RIGHT"

        return LivenessResult(
            is_live=is_live,
            status_text=status_text,
            look_center_done=self.look_center_done,
            turn_left_done=self.turn_left_done,
            turn_right_done=self.turn_right_done,
        )