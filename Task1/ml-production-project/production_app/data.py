"""Dataset loading and deterministic train/test splitting."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.config import RANDOM_STATE, TEST_SIZE


@dataclass(frozen=True)
class Dataset:
    features: NDArray[np.float64]
    targets: NDArray[np.int64]
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]


@dataclass(frozen=True)
class DatasetSplit:
    train_features: NDArray[np.float64]
    test_features: NDArray[np.float64]
    train_targets: NDArray[np.int64]
    test_targets: NDArray[np.int64]


def load_dataset() -> Dataset:
    """Load the Breast Cancer Wisconsin Diagnostic dataset bundled with scikit-learn."""
    bunch = load_breast_cancer()
    return Dataset(
        features=np.asarray(bunch.data, dtype=np.float64),
        targets=np.asarray(bunch.target, dtype=np.int64),
        feature_names=tuple(str(name) for name in bunch.feature_names),
        target_names=tuple(str(name) for name in bunch.target_names),
    )


def split_dataset(
    dataset: Dataset,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Split data while preserving class proportions and a reproducible seed."""
    train_features, test_features, train_targets, test_targets = train_test_split(
        dataset.features,
        dataset.targets,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.targets,
    )
    return DatasetSplit(
        train_features=train_features,
        test_features=test_features,
        train_targets=train_targets,
        test_targets=test_targets,
    )
