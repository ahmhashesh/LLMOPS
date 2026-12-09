"""Shared application configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_PATH = PROJECT_ROOT / "models" / "breast_cancer_logistic_regression.joblib"
