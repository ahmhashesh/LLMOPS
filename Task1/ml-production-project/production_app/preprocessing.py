"""Preprocessing components used by the training pipeline."""

from sklearn.preprocessing import StandardScaler


def create_preprocessor() -> StandardScaler:
    """Create a scaler that is fitted only on the training data."""
    return StandardScaler()
