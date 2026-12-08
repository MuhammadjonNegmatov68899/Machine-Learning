"""Lab 10: deployment, serving, testing, load testing and MLOps monitoring."""

from lab10.src.config import (
    LAB08_REFERENCE_ACCURACY,
    MODEL_ID,
    REGRESSION_SAMPLE_COUNT,
    REGRESSION_SAMPLE_SEED,
    REGRESSION_THRESHOLD,
)
from lab10.src.model import load_model_artifact, normalize_raw_image, validate_normalized_image

__all__ = [
    "LAB08_REFERENCE_ACCURACY",
    "MODEL_ID",
    "REGRESSION_SAMPLE_COUNT",
    "REGRESSION_SAMPLE_SEED",
    "REGRESSION_THRESHOLD",
    "load_model_artifact",
    "normalize_raw_image",
    "validate_normalized_image",
]
