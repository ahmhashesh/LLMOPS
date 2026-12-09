"""Model persistence and single-sample prediction helpers."""

from pathlib import Path

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from production_app.config import MODEL_PATH


def save_model(model: Pipeline, path: Path = MODEL_PATH) -> None:
    """Persist a fitted model, creating its parent directory when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Load a persisted scikit-learn pipeline."""
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a scikit-learn Pipeline in {path}")
    return model


def predict_sample(
    model: Pipeline,
    sample: NDArray[np.float64],
    target_names: tuple[str, ...],
) -> tuple[str, dict[str, float]]:
    """Predict one class and return its class-probability mapping."""
    sample_array = np.asarray(sample, dtype=np.float64)
    if sample_array.ndim == 1:
        sample_array = sample_array.reshape(1, -1)
    if sample_array.ndim != 2 or sample_array.shape != (1, model.n_features_in_):
        raise ValueError(
            f"Expected one sample with {model.n_features_in_} features, "
            f"got shape {sample_array.shape}"
        )

    predicted_class = int(model.predict(sample_array)[0])
    if not 0 <= predicted_class < len(target_names):
        raise ValueError(f"Predicted class index is out of range: {predicted_class}")

    probabilities = model.predict_proba(sample_array)[0]
    return target_names[predicted_class], {
        name: float(probability)
        for name, probability in zip(target_names, probabilities, strict=True)
    }
