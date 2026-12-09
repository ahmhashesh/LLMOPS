"""Held-out model evaluation."""

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationResults:
    accuracy: float
    report: str
    confusion: tuple[tuple[int, ...], ...]


def evaluate_model(
    model: Pipeline,
    features: NDArray[np.float64],
    targets: NDArray[np.int64],
    target_names: tuple[str, ...],
) -> EvaluationResults:
    """Calculate accuracy, per-class metrics, and a confusion matrix."""
    logger.info("Evaluating model on %d held-out samples", len(targets))
    try:
        predictions = model.predict(features)
        labels = np.arange(len(target_names))
        matrix = confusion_matrix(targets, predictions, labels=labels)
        results = EvaluationResults(
            accuracy=float(accuracy_score(targets, predictions)),
            report=classification_report(
                targets,
                predictions,
                labels=labels,
                target_names=target_names,
                zero_division=0,
            ),
            confusion=tuple(tuple(int(value) for value in row) for row in matrix),
        )
    except ValueError:
        logger.exception("Model evaluation failed")
        raise
    logger.info(
        "Evaluation completed: accuracy=%.3f, confusion_matrix=%s",
        results.accuracy,
        results.confusion,
    )
    return results
