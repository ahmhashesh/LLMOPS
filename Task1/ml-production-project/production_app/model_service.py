"""Model persistence and single-sample prediction helpers."""

import logging
import pickle
from pathlib import Path

import joblib
import numpy as np
import onnxruntime
from numpy.typing import NDArray
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from production_app.config import (
    MODEL_FORMAT,
    MODEL_PATH,
)

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when the configured model artifact cannot be loaded."""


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


def load_configured_model() -> Pipeline | onnxruntime.InferenceSession:
    """Load the configured model artifact in its selected format.

    Returns:
        A fitted scikit-learn pipeline for joblib artifacts or an ONNX Runtime
        inference session for ONNX artifacts.

    Raises:
        ModelUnavailableError: If the artifact is missing, malformed, or cannot
            be loaded.
    """
    try:
        if MODEL_FORMAT == "onnx":
            return load_onnx_model(MODEL_PATH)
        return load_model(MODEL_PATH)
    except (
        FileNotFoundError,
        OSError,
        EOFError,
        pickle.UnpicklingError,
        TypeError,
        NotFittedError,
        RuntimeError,
        ValueError,
        ImportError,
        AttributeError,
    ) as error:
        logger.error("Configured model artifact is unavailable")
        raise ModelUnavailableError(
            "Configured model artifact is unavailable"
        ) from error


def save_onnx_model(model: Pipeline, path: Path = MODEL_PATH) -> None:
    """Convert and persist a fitted pipeline as an ONNX model."""
    logger.info("Saving fitted ONNX model to %s", path)
    try:
        check_is_fitted(model)
    except NotFittedError:
        logger.exception("Cannot save an unfitted ONNX model")
        raise
    try:
        classifier_name = model.steps[-1][0]
        onnx_model = convert_sklearn(
            model,
            initial_types=[("features", FloatTensorType([None, model.n_features_in_]))],
            options={f"{classifier_name}__zipmap": False},
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(onnx_model.SerializeToString())
    except OSError, RuntimeError, TypeError, ValueError:
        logger.exception("Failed to save ONNX model to %s", path)
        raise
    logger.info("Saved fitted ONNX model to %s", path)


def load_onnx_model(
    path: Path = MODEL_PATH,
) -> onnxruntime.InferenceSession:
    """Load a persisted ONNX model using the CPU execution provider."""
    logger.info("Loading ONNX model from %s", path)
    if not path.is_file():
        logger.error("Saved ONNX model does not exist: %s", path)
        raise FileNotFoundError(path)
    try:
        model = onnxruntime.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
    except OSError, RuntimeError:
        logger.exception("Failed to load ONNX model from %s", path)
        raise
    logger.info("Loaded ONNX model from %s", path)
    return model


def save_configured_model(model: Pipeline) -> None:
    """Save a fitted pipeline in the configured serialization format."""
    if MODEL_FORMAT == "onnx":
        save_onnx_model(model, MODEL_PATH)
    else:
        save_model(model, MODEL_PATH)


def predict_from_saved_model(
    sample: NDArray[np.float64],
    target_names: tuple[str, ...],
) -> tuple[str, dict[str, float]]:
    """Load the configured artifact and predict one sample without training.

    Args:
        sample: One numeric observation in the model's feature order.
        target_names: Readable class labels in model class-index order.

    Returns:
        The readable predicted label and its class-probability mapping.

    Raises:
        ModelUnavailableError: If the configured artifact cannot be loaded.
        ValueError: If the sample or model output is invalid.
    """
    model = load_configured_model()
    if isinstance(model, onnxruntime.InferenceSession):
        return predict_onnx_sample(
            model,
            sample,
            target_names,
        )
    return predict_sample(model, sample, target_names)


def _prepare_prediction_input(
    sample: NDArray[np.float64],
    expected_features: int,
) -> NDArray[np.float64]:
    try:
        sample_array = np.asarray(sample, dtype=np.float64)
    except (TypeError, ValueError) as error:
        logger.error("Invalid prediction input: %s", error)
        raise ValueError("Prediction input must contain numeric values") from error
    if sample_array.ndim == 1:
        sample_array = sample_array.reshape(1, -1)
    if sample_array.ndim != 2 or sample_array.shape != (1, expected_features):
        error = ValueError(
            f"Expected one sample with {expected_features} features, "
            f"got shape {sample_array.shape}"
        )
        logger.error("Invalid prediction input: %s", error)
        raise error
    if not np.isfinite(sample_array).all():
        error = ValueError("Prediction input must contain only finite values")
        logger.error("Invalid prediction input: %s", error)
        raise error
    return sample_array


def _format_prediction(
    predicted_class: int,
    probabilities: NDArray[np.float32] | NDArray[np.float64],
    target_names: tuple[str, ...],
) -> tuple[str, dict[str, float]]:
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
    sample_array = _prepare_prediction_input(sample, model.n_features_in_)

    try:
        predicted_class = int(model.predict(sample_array)[0])
        probabilities = np.asarray(model.predict_proba(sample_array)[0])
    except ValueError:
        logger.exception("Prediction failed")
        raise
    return _format_prediction(predicted_class, probabilities, target_names)


def predict_onnx_sample(
    model: onnxruntime.InferenceSession,
    sample: NDArray[np.float64],
    target_names: tuple[str, ...],
) -> tuple[str, dict[str, float]]:
    """Predict one sample with a loaded ONNX model."""
    input_node = model.get_inputs()[0]
    feature_count = input_node.shape[1]
    if not isinstance(feature_count, int):
        error = ValueError("ONNX model input must have a fixed feature count")
        logger.error("ONNX prediction failed: %s", error)
        raise error
    sample_array = _prepare_prediction_input(sample, feature_count)
    try:
        outputs = model.run(
            None,
            {input_node.name: sample_array.astype(np.float32)},
        )
    except RuntimeError, ValueError:
        logger.exception("ONNX prediction failed")
        raise
    if len(outputs) != 2:
        error = RuntimeError(
            f"Expected label and probability outputs, received {len(outputs)}"
        )
        logger.error("ONNX prediction failed: %s", error)
        raise error
    predicted_class = int(outputs[0][0])
    probabilities = np.asarray(outputs[1][0])
    return _format_prediction(predicted_class, probabilities, target_names)
