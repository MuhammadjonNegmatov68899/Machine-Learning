"""Build the fixed PSI reference distribution from Fashion-MNIST training data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab10.src.config import (  # noqa: E402
    DEFAULT_DRIFT_REFERENCE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    RESULTS_DIR,
    resolve_fashion_mnist_root,
)
from lab10.src.monitoring import DriftReference, default_bin_edges, utc_now_iso  # noqa: E402


def build_reference(batch_size: int = 256) -> DriftReference:
    data_root = resolve_fashion_mnist_root(download=True)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((NORMALIZATION_MEAN,), (NORMALIZATION_STD,)),
        ]
    )
    dataset = datasets.FashionMNIST(
        root=str(data_root),
        train=True,
        download=True,
        transform=transform,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    edges = default_bin_edges()
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    total_pixels = 0
    value_sum = 0.0
    square_sum = 0.0
    n_images = 0

    for images, _ in loader:
        flat = images.squeeze(1).numpy().astype(np.float64).reshape(-1)
        batch_counts, _ = np.histogram(flat, bins=edges)
        counts += batch_counts
        total_pixels += flat.size
        value_sum += float(flat.sum())
        square_sum += float(np.square(flat).sum())
        n_images += int(images.shape[0])

    pixel_mean = value_sum / total_pixels
    variance = max(square_sum / total_pixels - pixel_mean**2, 0.0)
    proportions = counts.astype(np.float64) / float(counts.sum())

    return DriftReference(
        bin_edges=[float(value) for value in edges],
        proportions=[float(value) for value in proportions],
        n_images=n_images,
        pixel_mean=round(float(pixel_mean), 8),
        pixel_std=round(float(np.sqrt(variance)), 8),
        source="Fashion-MNIST train split (60,000 images)",
        preprocessing=f"ToTensor + Normalize(mean={NORMALIZATION_MEAN}, std={NORMALIZATION_STD})",
        created_at=utc_now_iso(),
    )


def main() -> None:
    reference = build_reference()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with DEFAULT_DRIFT_REFERENCE.open("w", encoding="utf-8") as handle:
        json.dump(reference.to_dict(), handle, indent=2)
    print(f"Wrote {DEFAULT_DRIFT_REFERENCE}")
    print(f"n_images={reference.n_images} mean={reference.pixel_mean:.4f} std={reference.pixel_std:.4f}")
    print(f"bins={len(reference.bin_edges) - 1} edges=[{reference.bin_edges[0]}, {reference.bin_edges[-1]}]")


if __name__ == "__main__":
    main()
