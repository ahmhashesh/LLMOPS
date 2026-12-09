"""Shared application configuration."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

APP_ENV = os.getenv("APP_ENV", "development").strip()

_log_level_name = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_LEVEL = logging.getLevelNamesMapping().get(_log_level_name)
if not isinstance(LOG_LEVEL, int):
    raise ValueError(f"Unsupported LOG_LEVEL: {_log_level_name}")

try:
    TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
except ValueError as error:
    raise ValueError("TEST_SIZE must be a number between 0 and 1") from error
if not 0 < TEST_SIZE < 1:
    raise ValueError("TEST_SIZE must be greater than 0 and less than 1")

try:
    RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
except ValueError as error:
    raise ValueError("RANDOM_STATE must be a non-negative integer") from error
if RANDOM_STATE < 0:
    raise ValueError("RANDOM_STATE must be a non-negative integer")

_default_model_path = PROJECT_ROOT / "models" / "breast_cancer_logistic_regression.joblib"
_configured_model_path = Path(
    os.getenv("MODEL_PATH", str(_default_model_path))
).expanduser()
MODEL_PATH = (
    _configured_model_path
    if _configured_model_path.is_absolute()
    else PROJECT_ROOT / _configured_model_path
).resolve()
