import logging
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from production_app import main
from production_app.data import Dataset
from production_app.model_service import load_model, predict_sample, save_model


def create_fitted_pipeline() -> Pipeline:
    features = np.array(
        [[0.0, 0.1], [0.2, 0.1], [0.8, 0.9], [1.0, 0.8]],
        dtype=np.float64,
    )
    targets = np.array([0, 0, 1, 1], dtype=np.int64)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    return model.fit(features, targets)


def test_saved_pipeline_preserves_prediction(tmp_path: Path) -> None:
    model = create_fitted_pipeline()
    sample = np.array([0.1, 0.2], dtype=np.float64)
    target_names = ("negative", "positive")
    artifact = tmp_path / "models" / "classifier.joblib"

    save_model(model, artifact)
    restored_model = load_model(artifact)

    assert predict_sample(restored_model, sample, target_names) == predict_sample(
        model, sample, target_names
    )


@pytest.mark.parametrize(
    "sample",
    [
        np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64),
        np.array([np.nan, 0.2], dtype=np.float64),
    ],
)
def test_prediction_rejects_invalid_input(
    sample: NDArray[np.float64],
) -> None:
    model = create_fitted_pipeline()

    with pytest.raises(ValueError):
        predict_sample(model, sample, ("negative", "positive"))


def test_prediction_workflow_does_not_retrain(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dataset = Dataset(
        features=np.array([[0.1, 0.2]], dtype=np.float64),
        targets=np.array([0], dtype=np.int64),
        feature_names=("first", "second"),
        target_names=("negative", "positive"),
    )
    monkeypatch.setattr(main, "load_dataset", lambda: dataset)
    monkeypatch.setattr(main, "load_model", create_fitted_pipeline)

    def fail_if_training_is_called(*args: object, **kwargs: object) -> None:
        pytest.fail("prediction workflow must not train a model")

    monkeypatch.setattr(main, "train_model", fail_if_training_is_called)
    caplog.set_level(logging.INFO)

    main.predict_workflow()

    assert "Prediction for dataset sample 0" in caplog.text
