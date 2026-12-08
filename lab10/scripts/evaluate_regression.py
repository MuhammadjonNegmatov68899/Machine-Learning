"""Evaluate regression accuracy on exactly 1,000 fixed Fashion-MNIST test images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab10.src.config import (  # noqa: E402
    LAB08_REFERENCE_ACCURACY,
    REGRESSION_SAMPLE_COUNT,
    REGRESSION_SAMPLE_SEED,
    REGRESSION_THRESHOLD,
    RESULTS_DIR,
)
from lab10.src.data import load_fmnist_split  # noqa: E402
from lab10.src.model import ModelArtifact, load_model_artifact  # noqa: E402


def run_regression(
    artifact: ModelArtifact,
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 128,
) -> dict[str, object]:
    """Compute top-1 accuracy over the provided images using softmax predictions."""
    image_tensor = torch.from_numpy(images).unsqueeze(1)
    correct = 0
    predictions: list[int] = []
    with torch.inference_mode():
        for start in range(0, image_tensor.shape[0], batch_size):
            logits = artifact.model(image_tensor[start : start + batch_size])
            batch_preds = logits.argmax(dim=1).tolist()
            predictions.extend(batch_preds)
            batch_labels = labels[start : start + batch_size]
            correct += int(sum(int(pred) == int(truth) for pred, truth in zip(batch_preds, batch_labels)))

    total = int(image_tensor.shape[0])
    accuracy = float(correct / total) if total > 0 else 0.0
    return {
        "n_images": total,
        "correct": correct,
        "accuracy": round(accuracy, 6),
        "laboratory_reference_accuracy": LAB08_REFERENCE_ACCURACY,
        "regression_threshold": REGRESSION_THRESHOLD,
        "seed": REGRESSION_SAMPLE_SEED,
        "test_indices": [0, total - 1],
        "split": "official Fashion-MNIST test split (train=False)",
        "pass": bool(accuracy >= REGRESSION_THRESHOLD),
        "predictions_head": predictions[:20],
        "labels_head": [int(value) for value in labels[:20]],
    }


def main() -> None:
    artifact = load_model_artifact()
    images, labels = load_fmnist_split(
        train=False,
        indices=list(range(REGRESSION_SAMPLE_COUNT)),
        batch_size=REGRESSION_SAMPLE_COUNT,
    )
    result = run_regression(artifact, images, labels)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "regression_results.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print(f"n_images: {result['n_images']}")
    print(f"accuracy: {result['accuracy']:.4f}")
    print(f"threshold: {result['regression_threshold']:.4f}")
    print(f"pass: {result['pass']}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()