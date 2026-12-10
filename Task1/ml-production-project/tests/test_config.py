import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from production_app.config import PROJECT_ROOT, Settings, load_settings


def test_settings_load_environment_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("MODEL_FORMAT", "ONNX")
    monkeypatch.setenv("MODEL_PATH", "models/test.joblib")
    monkeypatch.setenv("TEST_SIZE", "0.25")
    monkeypatch.setenv("RANDOM_STATE", "7")
    monkeypatch.setenv("MODEL_MAX_ITER", "1234")
    monkeypatch.setenv("PREDICTION_SAMPLE_INDEX", "3")

    settings = load_settings()

    assert settings.app_env == "test"
    assert settings.log_level == "DEBUG"
    assert settings.log_level_value == logging.DEBUG
    assert settings.model_format == "onnx"
    assert settings.model_path == (PROJECT_ROOT / "models/test.joblib").resolve()
    assert settings.model_artifact_path == (PROJECT_ROOT / "models/test.onnx").resolve()
    assert settings.test_size == 0.25
    assert settings.random_state == 7
    assert settings.model_max_iter == 1234
    assert settings.prediction_sample_index == 3


def test_settings_reads_log_level_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "warning")

    assert Settings().log_level == "WARNING"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("app_env", " "),
        ("log_level", "TRACE"),
        ("model_format", "pickle"),
        ("test_size", 0),
        ("test_size", 1),
        ("random_state", -1),
        ("model_max_iter", 0),
        ("prediction_sample_index", -1),
    ],
)
def test_settings_reject_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_absolute_model_path_is_preserved(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"

    settings = Settings(model_path=model_path)

    assert settings.model_path == model_path
