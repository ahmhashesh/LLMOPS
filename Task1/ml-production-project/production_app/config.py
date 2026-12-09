"""Validated application settings."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "breast_cancer_logistic_regression.joblib"
)

load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    """Validated runtime settings loaded from environment variables."""

    model_config = ConfigDict(frozen=True, validate_default=True)

    app_env: str = Field(default="development", min_length=1)
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    model_path: Path = _DEFAULT_MODEL_PATH
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = Field(default=42, ge=0)
    model_max_iter: int = Field(default=1000, ge=1)
    prediction_sample_index: int = Field(default=0, ge=0)

    @field_validator("app_env")
    @classmethod
    def normalize_app_env(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("APP_ENV must not be empty")
        return normalized

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in logging.getLevelNamesMapping():
            raise ValueError(f"Unsupported LOG_LEVEL: {normalized}")
        return normalized

    @field_validator("model_path")
    @classmethod
    def resolve_model_path(cls, value: Path) -> Path:
        resolved = value if value.is_absolute() else PROJECT_ROOT / value
        return resolved.resolve()

    @property
    def log_level_value(self) -> int:
        """Return the numeric logging level corresponding to ``log_level``."""
        return logging.getLevelNamesMapping()[self.log_level]


def load_settings() -> Settings:
    """Build validated settings from environment variables and defaults."""
    return Settings.model_validate(
        {
            "app_env": os.getenv("APP_ENV", "development"),
            "model_path": os.getenv("MODEL_PATH", str(_DEFAULT_MODEL_PATH)),
            "test_size": os.getenv("TEST_SIZE", "0.2"),
            "random_state": os.getenv("RANDOM_STATE", "42"),
            "model_max_iter": os.getenv("MODEL_MAX_ITER", "1000"),
            "prediction_sample_index": os.getenv("PREDICTION_SAMPLE_INDEX", "0"),
        }
    )


settings = load_settings()

APP_ENV = settings.app_env
LOG_LEVEL = settings.log_level_value
MODEL_PATH = settings.model_path
TEST_SIZE = settings.test_size
RANDOM_STATE = settings.random_state
MODEL_MAX_ITER = settings.model_max_iter
PREDICTION_SAMPLE_INDEX = settings.prediction_sample_index
