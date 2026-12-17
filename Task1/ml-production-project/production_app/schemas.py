"""Pydantic schemas for the FastAPI application."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

FEATURE_NAMES = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
)
FEATURE_COUNT = len(FEATURE_NAMES)


class PredictionRequest(BaseModel):
    """One observation containing the exact Task 01 feature names."""

    model_config = ConfigDict(extra="forbid")

    mean_radius: StrictFloat = Field(
        alias="mean radius",
        allow_inf_nan=False,
    )
    mean_texture: StrictFloat = Field(
        alias="mean texture",
        allow_inf_nan=False,
    )
    mean_perimeter: StrictFloat = Field(
        alias="mean perimeter",
        allow_inf_nan=False,
    )
    mean_area: StrictFloat = Field(alias="mean area", allow_inf_nan=False)
    mean_smoothness: StrictFloat = Field(
        alias="mean smoothness",
        allow_inf_nan=False,
    )
    mean_compactness: StrictFloat = Field(
        alias="mean compactness",
        allow_inf_nan=False,
    )
    mean_concavity: StrictFloat = Field(
        alias="mean concavity",
        allow_inf_nan=False,
    )
    mean_concave_points: StrictFloat = Field(
        alias="mean concave points",
        allow_inf_nan=False,
    )
    mean_symmetry: StrictFloat = Field(
        alias="mean symmetry",
        allow_inf_nan=False,
    )
    mean_fractal_dimension: StrictFloat = Field(
        alias="mean fractal dimension",
        allow_inf_nan=False,
    )
    radius_error: StrictFloat = Field(
        alias="radius error",
        allow_inf_nan=False,
    )
    texture_error: StrictFloat = Field(
        alias="texture error",
        allow_inf_nan=False,
    )
    perimeter_error: StrictFloat = Field(
        alias="perimeter error",
        allow_inf_nan=False,
    )
    area_error: StrictFloat = Field(alias="area error", allow_inf_nan=False)
    smoothness_error: StrictFloat = Field(
        alias="smoothness error",
        allow_inf_nan=False,
    )
    compactness_error: StrictFloat = Field(
        alias="compactness error",
        allow_inf_nan=False,
    )
    concavity_error: StrictFloat = Field(
        alias="concavity error",
        allow_inf_nan=False,
    )
    concave_points_error: StrictFloat = Field(
        alias="concave points error",
        allow_inf_nan=False,
    )
    symmetry_error: StrictFloat = Field(
        alias="symmetry error",
        allow_inf_nan=False,
    )
    fractal_dimension_error: StrictFloat = Field(
        alias="fractal dimension error",
        allow_inf_nan=False,
    )
    worst_radius: StrictFloat = Field(
        alias="worst radius",
        allow_inf_nan=False,
    )
    worst_texture: StrictFloat = Field(
        alias="worst texture",
        allow_inf_nan=False,
    )
    worst_perimeter: StrictFloat = Field(
        alias="worst perimeter",
        allow_inf_nan=False,
    )
    worst_area: StrictFloat = Field(alias="worst area", allow_inf_nan=False)
    worst_smoothness: StrictFloat = Field(
        alias="worst smoothness",
        allow_inf_nan=False,
    )
    worst_compactness: StrictFloat = Field(
        alias="worst compactness",
        allow_inf_nan=False,
    )
    worst_concavity: StrictFloat = Field(
        alias="worst concavity",
        allow_inf_nan=False,
    )
    worst_concave_points: StrictFloat = Field(
        alias="worst concave points",
        allow_inf_nan=False,
    )
    worst_symmetry: StrictFloat = Field(
        alias="worst symmetry",
        allow_inf_nan=False,
    )
    worst_fractal_dimension: StrictFloat = Field(
        alias="worst fractal dimension",
        allow_inf_nan=False,
    )

    def feature_vector(self) -> tuple[float, ...]:
        """Return features in the saved pipeline's expected dataset order.

        Returns:
            A 30-element tuple whose values correspond to ``FEATURE_NAMES``.
        """
        values = self.model_dump(by_alias=True)
        return tuple(float(values[name]) for name in FEATURE_NAMES)


class PredictionResponse(BaseModel):
    """Predicted class and its readable label."""

    predicted_class: int
    label: str


class HealthResponse(BaseModel):
    """Service and model availability status."""

    status: Literal["healthy", "unhealthy"]
    model: Literal["available", "unavailable"]
