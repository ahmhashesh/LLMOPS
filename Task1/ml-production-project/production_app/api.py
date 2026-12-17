"""FastAPI endpoints for the saved breast-cancer classifier."""

import logging

import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from production_app.model_service import (
    ModelUnavailableError,
    load_configured_model,
    predict_from_saved_model,
)
from production_app.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

TARGET_NAMES = ("malignant", "benign")


app = FastAPI(title="Breast Cancer Classification API")


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    """Return helpful validation details without echoing request values."""
    details = [
        {
            "type": item["type"],
            "loc": list(item["loc"]),
            "msg": item["msg"],
        }
        for item in error.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": details},
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse | JSONResponse:
    """Report whether the configured model artifact can be loaded."""
    try:
        load_configured_model()
    except ModelUnavailableError:
        logger.exception("Model artifact is unavailable")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "model": "unavailable"},
        )
    return HealthResponse(status="healthy", model="available")


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict one observation using the configured saved pipeline."""
    try:
        label, _ = predict_from_saved_model(
            np.asarray(request.feature_vector(), dtype=np.float64),
            TARGET_NAMES,
        )
    except ModelUnavailableError:
        logger.exception("Model artifact is unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is unavailable",
        ) from None
    except ValueError:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        ) from None

    try:
        predicted_class = TARGET_NAMES.index(label)
    except ValueError:
        logger.error("Model returned an unknown label: %s", label)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        ) from None
    return PredictionResponse(predicted_class=predicted_class, label=label)
