"""Focused tests for the FastAPI application."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from production_app import api
from production_app.model_service import ModelUnavailableError
from production_app.schemas import FEATURE_COUNT, FEATURE_NAMES


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


def valid_request() -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, [0.0] * FEATURE_COUNT, strict=True))


def test_health_reports_available_model(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "load_configured_model", lambda: object())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model": "available"}


def test_health_reports_unavailable_model(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_load() -> object:
        raise ModelUnavailableError

    monkeypatch.setattr(api, "load_configured_model", fail_to_load)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unhealthy", "model": "unavailable"}


def test_predict_returns_class_and_label(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_prediction(
        sample: NDArray[np.float64],
        target_names: tuple[str, ...],
    ) -> tuple[str, dict[str, float]]:
        assert sample.shape == (FEATURE_COUNT,)
        assert target_names == api.TARGET_NAMES
        return "benign", {"malignant": 0.1, "benign": 0.9}

    monkeypatch.setattr(api, "predict_from_saved_model", fake_prediction)

    response = client.post("/predict", json=valid_request())

    assert response.status_code == 200
    assert response.json() == {"predicted_class": 1, "label": "benign"}


@pytest.mark.parametrize(
    "payload",
    [
        {name: 0.0 for name in FEATURE_NAMES[:-1]},
        {**valid_request(), "mean radius": "0.0"},
        {**valid_request(), "mean radius": float("nan")},
        {**valid_request(), "mean radius": float("inf")},
        {**valid_request(), "unexpected": 0.0},
    ],
)
def test_predict_rejects_malformed_observation(
    client: TestClient,
    payload: dict[str, object],
) -> None:
    response = client.post(
        "/predict",
        content=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert "detail" in response.json()
    assert "input" not in response.json()["detail"][0]


def test_predict_reports_unavailable_model(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_predict(
        sample: NDArray[np.float64],
        target_names: tuple[str, ...],
    ) -> tuple[str, dict[str, float]]:
        raise ModelUnavailableError

    monkeypatch.setattr(api, "predict_from_saved_model", fail_to_predict)

    response = client.post("/predict", json=valid_request())

    assert response.status_code == 503
    assert response.json() == {"detail": "Model artifact is unavailable"}
