"""Pydantic request and response schemas for the Lab 10 API."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from lab10.src.config import INPUT_MAX, INPUT_MIN, INPUT_SHAPE


class PredictRequest(BaseModel):
    """A single normalized float32 28x28 grayscale image."""

    model_config = ConfigDict(extra="forbid")

    image: list[list[float]] = Field(
        ...,
        description="Row-major 28x28 matrix of normalized float32 pixel values.",
    )

    @field_validator("image")
    @classmethod
    def validate_image(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != INPUT_SHAPE[0]:
            raise ValueError(f"image must contain exactly {INPUT_SHAPE[0]} rows, got {len(value)}")
        for row_index, row in enumerate(value):
            if len(row) != INPUT_SHAPE[1]:
                raise ValueError(
                    f"row {row_index} must contain exactly {INPUT_SHAPE[1]} values, got {len(row)}"
                )
        array = np.asarray(value, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError("image contains NaN or infinity")
        minimum = float(array.min())
        maximum = float(array.max())
        if minimum < INPUT_MIN or maximum > INPUT_MAX:
            raise ValueError(
                f"image values must lie in [{INPUT_MIN}, {INPUT_MAX}] after normalization; "
                f"observed [{minimum:.4f}, {maximum:.4f}]"
            )
        return value


class PredictionResponse(BaseModel):
    predicted_class: int
    class_probabilities: list[float]
    confidence: float
    model_id: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_id: str | None
    architecture: str | None
    artifact_path: str | None
    uptime_seconds: float


class ErrorResponse(BaseModel):
    detail: str
    errors: list[dict[str, Any]] | None = None


def probabilities_are_valid(probabilities: list[float], tolerance: float = 1e-5) -> bool:
    """Check finite values in [0, 1] that sum to one within tolerance."""
    if len(probabilities) != 10:
        return False
    if any(not math.isfinite(value) for value in probabilities):
        return False
    if any(value < 0.0 or value > 1.0 for value in probabilities):
        return False
    return abs(sum(probabilities) - 1.0) <= tolerance
