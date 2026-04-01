"""Global configuration for the biometric system project."""

from pathlib import Path

# Camera settings
CAMERA_INDEX: int = 0
WINDOW_NAME: str = "Biometric System"
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720

# Recognition settings
RECOGNITION_CONFIRM_FRAMES: int = 5
RECOGNITION_EVENT_COOLDOWN_SECONDS: int = 10
UNKNOWN_LABEL: str = "Unknown"

# Project paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
DATA_DIR: Path = BASE_DIR / "data"
FACES_DIR: Path = DATA_DIR / "faces"
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
LOGS_DIR: Path = DATA_DIR / "logs"
DB_DIR: Path = DATA_DIR / "db"

EVENTS_LOG_PATH: Path = LOGS_DIR / "events.json"
DATABASE_PATH: Path = DB_DIR / "biometric_system.db"