"""Model artifact loading, input validation and inference for Lab 10."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from lab10.src.config import (
    DEFAULT_MODEL_PATH,
    INPUT_MAX,
    INPUT_MIN,
    INPUT_SHAPE,
    LAB08_REFERENCE_ACCURACY,
    MODEL_ARCHITECTURE,
    MODEL_ID,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    REPO_ROOT,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class InvalidImageError(ValueError):
    """Raised when an image does not satisfy the serving contract."""


@dataclass(frozen=True)
class Prediction:
    predicted_class: int
    class_probabilities: list[float]
    confidence: float


@dataclass(frozen=True)
class ModelArtifact:
    model: torch.nn.Module
    model_id: str
    architecture: str
    artifact_path: str
    parameter_count: int
    reference_accuracy: float

    def predict(self, normalized_image: np.ndarray) -> Prediction:
        tensor = to_model_tensor(normalized_image)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        probs = [float(value) for value in probabilities.tolist()]
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        return Prediction(
            predicted_class=predicted_class,
            class_probabilities=probs,
            confidence=confidence,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "artifact_path": self.artifact_path,
            "parameter_count": self.parameter_count,
            "reference_accuracy": self.reference_accuracy,
            "input_shape": list(INPUT_SHAPE),
            "input_dtype": "float32",
            "input_range": [INPUT_MIN, INPUT_MAX],
            "normalization": {
                "mean": NORMALIZATION_MEAN,
                "std": NORMALIZATION_STD,
            },
            "output": "10 class probabilities (softmax)",
        }


def normalize_raw_image(raw_image: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert a raw 28x28 image in [0, 1] to the Lab 7 normalized representation."""
    array = _as_float_array(raw_image, name="raw_image")
    _require_shape(array, name="raw_image")
    if not np.isfinite(array).all():
        raise InvalidImageError("raw_image contains NaN or infinity")
    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        raise InvalidImageError("raw_image values must lie in [0, 1] for raw pixel input")
    normalized = (array - NORMALIZATION_MEAN) / NORMALIZATION_STD
    return normalized.astype(np.float32)


def validate_normalized_image(image: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Validate a normalized float32 28x28 grayscale image and return a copy."""
    array = _as_float_array(image, name="image")
    _require_shape(array, name="image")
    if not np.isfinite(array).all():
        raise InvalidImageError("image contains NaN or infinity")
    minimum = float(array.min())
    maximum = float(array.max())
    if minimum < INPUT_MIN or maximum > INPUT_MAX:
        raise InvalidImageError(
            f"image values must lie in [{INPUT_MIN}, {INPUT_MAX}] after normalization; "
            f"observed [{minimum:.4f}, {maximum:.4f}]"
        )
    return array.astype(np.float32, copy=True)


def to_model_tensor(normalized_image: np.ndarray) -> torch.Tensor:
    """Build a float32 tensor of shape (1, 1, 28, 28) on CPU."""
    array = validate_normalized_image(normalized_image)
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)


def load_model_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> ModelArtifact:
    """Load the Lab 7 BaselineCNN checkpoint once and return an eval-mode artifact."""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}. "
            "Expected the tracked Lab 7 artifact lab07/checkpoints/baseline_teacher.pt. "
            "Restore it from the repository or set LAB10_MODEL_PATH."
        )

    from lab07.src.models import BaselineCNN

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model = BaselineCNN()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return ModelArtifact(
        model=model,
        model_id=MODEL_ID,
        architecture=MODEL_ARCHITECTURE,
        artifact_path=str(checkpoint_path.relative_to(REPO_ROOT))
        if checkpoint_path.is_relative_to(REPO_ROOT)
        else str(checkpoint_path),
        parameter_count=model.count_parameters(),
        reference_accuracy=LAB08_REFERENCE_ACCURACY,
    )


def _as_float_array(value: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise InvalidImageError(f"{name} must be a rectangular numeric array") from exc
    if array.dtype != np.float32:
        raise InvalidImageError(f"{name} must be convertible to float32")
    return array


def _require_shape(array: np.ndarray, name: str) -> None:
    if array.shape != INPUT_SHAPE:
        raise InvalidImageError(
            f"{name} must have shape {INPUT_SHAPE}, got {tuple(array.shape)}"
        )
