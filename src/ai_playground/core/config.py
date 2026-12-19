"""Shared application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_models_dir() -> Path:
    """Resolve the repository's models directory independently of cwd."""
    return Path(__file__).resolve().parents[3] / "models"


class Settings(BaseSettings):
    """Common settings; environment variables use the ``AI_PLAYGROUND_`` prefix."""

    model_config = SettingsConfigDict(
        env_prefix="AI_PLAYGROUND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    models_dir: Path = Field(default_factory=_default_models_dir)
    default_model: str = "gemini-2.5-flash"
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance.

    Clear the cache with ``get_settings.cache_clear()`` after changing the
    environment in a long-running process or in a test.
    """
    return Settings()
