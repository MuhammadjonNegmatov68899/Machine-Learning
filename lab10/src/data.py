"""Reusable Fashion-MNIST loading for monitoring and drift scripts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from lab10.src.config import NORMALIZATION_MEAN, NORMALIZATION_STD, REPO_ROOT, resolve_fashion_mnist_root

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((NORMALIZATION_MEAN,), (NORMALIZATION_STD,)),
        ]
    )


def load_fmnist_split(
    train: bool = False,
    indices: Sequence[int] | None = None,
    root: Path | str | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized float32 images (N, 28, 28) and integer labels (N,)."""
    data_root = Path(root) if root is not None else resolve_fashion_mnist_root(download=True)
    dataset = datasets.FashionMNIST(
        root=str(data_root),
        train=train,
        download=True,
        transform=_transform(),
    )

    if indices is not None:
        idx = list(indices)
        xs = np.empty((len(idx), 28, 28), dtype=np.float32)
        ys = np.empty((len(idx),), dtype=np.int64)
        for position, index in enumerate(idx):
            image, label = dataset[int(index)]
            xs[position] = image.squeeze(0).numpy()
            ys[position] = int(label)
        return xs, ys

    tensors: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for images, targets in loader:
        tensors.append(images.squeeze(1).numpy())
        labels.append(targets.numpy())
    return np.concatenate(tensors, axis=0), np.concatenate(labels, axis=0)