"""Held-out model evaluation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline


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
    predictions = model.predict(features)
    labels = np.arange(len(target_names))
    matrix = confusion_matrix(targets, predictions, labels=labels)
    return EvaluationResults(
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
