"""Model persistence and single-sample prediction helpers."""

import logging
import pickle
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from production_app.config import MODEL_PATH

logger = logging.getLogger(__name__)


def save_model(model: Pipeline, path: Path = MODEL_PATH) -> None:
    """Persist a fitted model, creating its parent directory when needed."""
    logger.info("Saving fitted model to %s", path)
    try:
        check_is_fitted(model)
    except NotFittedError:
        logger.exception("Cannot save an unfitted model")
        raise
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
    except OSError:
        logger.exception("Failed to save model to %s", path)
        raise
    logger.info("Saved fitted model to %s", path)


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Load a persisted scikit-learn pipeline."""
    logger.info("Loading fitted model from %s", path)
    try:
        model = joblib.load(path)
    except FileNotFoundError:
        logger.error("Saved model does not exist: %s", path)
        raise
    except OSError, EOFError, pickle.UnpicklingError:
        logger.exception("Failed to load model from %s", path)
        raise
    if not isinstance(model, Pipeline):
        logger.error("Saved artifact is not a scikit-learn Pipeline: %s", path)
        raise TypeError(f"Expected a scikit-learn Pipeline in {path}")
    try:
        check_is_fitted(model)
    except NotFittedError:
        logger.exception("Saved pipeline is not fitted: %s", path)
        raise
    logger.info("Loaded fitted model from %s", path)
    return model


def predict_sample(
    model: Pipeline,
    sample: NDArray[np.float64],
    target_names: tuple[str, ...],
) -> tuple[str, dict[str, float]]:
    """Predict one class and return its class-probability mapping."""
    try:
        check_is_fitted(model)
    except NotFittedError:
        logger.exception("Cannot predict with an unfitted model")
        raise
    try:
        sample_array = np.asarray(sample, dtype=np.float64)
    except (TypeError, ValueError) as error:
        logger.error("Invalid prediction input: %s", error)
        raise ValueError("Prediction input must contain numeric values") from error
    if sample_array.ndim == 1:
        sample_array = sample_array.reshape(1, -1)
    if sample_array.ndim != 2 or sample_array.shape != (1, model.n_features_in_):
        error = ValueError(
            f"Expected one sample with {model.n_features_in_} features, "
            f"got shape {sample_array.shape}"
        )
        logger.error("Invalid prediction input: %s", error)
        raise error
    if not np.isfinite(sample_array).all():
        error = ValueError("Prediction input must contain only finite values")
        logger.error("Invalid prediction input: %s", error)
        raise error

    try:
        predicted_class = int(model.predict(sample_array)[0])
        probabilities = model.predict_proba(sample_array)[0]
    except ValueError:
        logger.exception("Prediction failed")
        raise
    if not 0 <= predicted_class < len(target_names):
        error = ValueError(f"Predicted class index is out of range: {predicted_class}")
        logger.error("Prediction failed: %s", error)
        raise error

    result = (
        target_names[predicted_class],
        {
            name: float(probability)
            for name, probability in zip(target_names, probabilities, strict=True)
        },
    )
    logger.info("Predicted class: %s", result[0])
    return result
