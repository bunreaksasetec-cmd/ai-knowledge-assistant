"""Application configuration: fixed limits, environment variables and user settings.

Two kinds of configuration live here:

* ``AppConfig``  - set by the developer through environment variables / ``.env``.
* ``Settings``   - changed by the user on the Settings page and saved to disk.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read an integer environment variable, falling back to the default if invalid."""
    try:
        value = int(os.getenv(name, default))
    except ValueError:
        logger.warning("%s is not a whole number; using %s", name, default)
        return default
    return min(max(value, minimum), maximum)


def _env_url(name: str, default: str) -> str:
    value = (os.getenv(name) or default).strip().rstrip("/")
    if "://" not in value:
        value = f"http://{value}"
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        logger.warning("%s is not a valid URL; using %s", name, default)
        return default
    # 0.0.0.0 is a listen address (used by the Ollama server), not one we can connect to.
    return value.replace("//0.0.0.0", "//localhost")


@dataclass(frozen=True)
class AppConfig:
    """Developer-level configuration (read once at start-up)."""

    ollama_host: str
    embedding_model: str
    default_model: str
    data_dir: Path
    max_file_mb: int
    max_pages: int
    num_ctx: int

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def registry_file(self) -> Path:
        return self.data_dir / "registry.json"

    @property
    def settings_file(self) -> Path:
        return self.data_dir / "settings.json"

    @classmethod
    def from_env(cls) -> "AppConfig":
        data_dir = Path(os.getenv("DATA_DIR") or PROJECT_ROOT / "data")
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        return cls(
            ollama_host=_env_url("OLLAMA_HOST", "http://localhost:11434"),
            embedding_model=os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2",
            default_model=os.getenv("OLLAMA_MODEL") or "llama3.2",
            data_dir=data_dir,
            max_file_mb=_env_int("MAX_FILE_MB", 20, 1, 100),
            max_pages=_env_int("MAX_PAGES", 1000, 1, 5000),
            num_ctx=_env_int("OLLAMA_NUM_CTX", 4096, 2048, 32768),
        )


# Allowed ranges for user settings: name -> (minimum, maximum)
LIMITS: dict[str, tuple[float, float]] = {
    "top_k": (1, 10),
    "chunk_size": (200, 2000),
    "chunk_overlap": (0, 500),
    "temperature": (0.0, 1.0),
    "similarity_threshold": (0.0, 0.9),
}
_INTEGER_FIELDS = {"top_k", "chunk_size", "chunk_overlap"}


@dataclass
class Settings:
    """User-adjustable settings."""

    model: str = "llama3.2"
    top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 120
    temperature: float = 0.1
    similarity_threshold: float = 0.15

    def validate(self) -> list[str]:
        """Return a list of human-readable problems (empty when everything is valid)."""
        errors: list[str] = []
        if not isinstance(self.model, str) or not self.model.strip():
            errors.append("Model name cannot be empty.")
        for name, (low, high) in LIMITS.items():
            value = getattr(self, name)
            label = name.replace("_", " ").capitalize()
            allowed = int if name in _INTEGER_FIELDS else (int, float)
            if isinstance(value, bool) or not isinstance(value, allowed):
                errors.append(f"{label} must be a {'whole ' if name in _INTEGER_FIELDS else ''}number.")
            elif not low <= value <= high:
                errors.append(f"{label} must be between {low} and {high}.")
        if not errors and self.chunk_overlap > self.chunk_size // 2:
            errors.append("Chunk overlap cannot be more than half of the chunk size.")
        return errors


def load_settings(config: AppConfig) -> Settings:
    """Load saved settings; any missing or invalid file falls back to defaults."""
    defaults = Settings(model=config.default_model)
    try:
        stored = json.loads(config.settings_file.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Settings)}
        settings = Settings(**{**asdict(defaults), **{k: v for k, v in stored.items() if k in known}})
    except FileNotFoundError:
        return defaults
    except (OSError, ValueError, TypeError, AttributeError):
        logger.warning("Settings file is unreadable; using defaults")
        return defaults
    return defaults if settings.validate() else settings


def write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON through a temporary file so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def save_settings(config: AppConfig, settings: Settings) -> None:
    errors = settings.validate()
    if errors:
        raise ValueError(" ".join(errors))
    write_json_atomic(config.settings_file, asdict(settings))
