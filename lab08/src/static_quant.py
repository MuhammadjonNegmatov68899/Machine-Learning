"""
Task 3: Static Quantization Module.

Applies post-training static quantization (PTQ) using PyTorch's native eager mode API.
- Implements Quantizable model architectures with QuantStub / DeQuantStub.
- Performs layer fusion (Conv2d+ReLU and Linear+ReLU).
- Samples exactly 500 representative stratified calibration images from the training distribution.
- Calibrates activation observers using qnnpack backend on CPU.
- Converts to INT8 quantized model, evaluates accuracy, model size, and CPU latency.
"""

from typing import Dict, Any, List, Tuple, Optional
import os
from pathlib import Path
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.ao.quantization as quantization

from lab07.src.models import BaselineCNN, StudentCNN


class QuantizableBaselineCNN(BaselineCNN):
    """
    Quantizable variant of BaselineCNN for eager mode post-training static quantization.
    Wraps forward pass between QuantStub and DeQuantStub and provides layer fusion.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quant = quantization.QuantStub()
        self.dequant = quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.relu1(self.conv1(x))
        x = self.pool1(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.pool3(self.pool2(self.relu4(self.conv4(x))))
        x = self.flatten(x)
        x = self.relu_fc(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> None:
        """
        Fuses Conv2d + ReLU and Linear + ReLU pairs to reduce memory bandwidth
        and improve quantized execution performance.
        """
        quantization.fuse_modules(
            self,
            [
                ["conv1", "relu1"],
                ["conv2", "relu2"],
                ["conv3", "relu3"],
                ["conv4", "relu4"],
                ["fc1", "relu_fc"],
            ],
            inplace=True,
        )


class QuantizableStudentCNN(StudentCNN):
    """
    Quantizable variant of StudentCNN for static quantization.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quant = quantization.QuantStub()
        self.dequant = quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu_fc(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> None:
        quantization.fuse_modules(
            self,
            [
                ["conv1", "relu1"],
                ["conv2", "relu2"],
                ["conv3", "relu3"],
                ["fc1", "relu_fc"],
            ],
            inplace=True,
        )


def build_stratified_calibration_subset(
    train_dataset: torch.utils.data.Dataset,
    total_samples: int = 500,
    num_classes: int = 10,
    seed: int = 42,
) -> Tuple[Subset, Dict[int, int]]:
    """
    Extracts exactly `total_samples` images using balanced stratified sampling
    (e.g., exactly 50 samples per class for Fashion-MNIST 10 classes).

    Returns:
        subset: torch.utils.data.Subset containing the selected samples.
        class_distribution: Dictionary mapping class index to count.
    """
    samples_per_class = total_samples // num_classes
    class_indices: Dict[int, List[int]] = {c: [] for c in range(num_classes)}

    # Scan dataset targets
    # train_dataset can be a Subset (e.g. from random_split) or direct Dataset
    for idx in range(len(train_dataset)):
        item = train_dataset[idx]
        target = int(item[1])
        class_indices[target].append(idx)

    rng = np.random.RandomState(seed)
    selected_indices: List[int] = []
    class_counts: Dict[int, int] = {}

    for c in range(num_classes):
        available = class_indices[c]
        if len(available) < samples_per_class:
            chosen = available
        else:
            chosen = rng.choice(available, size=samples_per_class, replace=False).tolist()
        selected_indices.extend(chosen)
        class_counts[c] = len(chosen)

    # If any remainder, sample randomly without replacement
    remainder = total_samples - len(selected_indices)
    if remainder > 0:
        remaining_all = list(set(range(len(train_dataset))) - set(selected_indices))
        extra = rng.choice(remaining_all, size=remainder, replace=False).tolist()
        selected_indices.extend(extra)
        for idx in extra:
            c = int(train_dataset[idx][1])
            class_counts[c] = class_counts.get(c, 0) + 1

    # Ensure exact length
    assert len(selected_indices) == total_samples, f"Expected {total_samples}, got {len(selected_indices)}"

    calibration_subset = Subset(train_dataset, selected_indices)
    return calibration_subset, class_counts


def apply_static_quantization(
    quantizable_model: nn.Module,
    calibration_loader: DataLoader,
    backend: str = "qnnpack",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Executes post-training static quantization:
    1. Sets qnnpack engine backend.
    2. Fuses modules.
    3. Prepares model with observers.
    4. Calibrates activation ranges using representative images.
    5. Converts to quantized INT8 model.

    Returns:
        quantized_model: Converted INT8 PyTorch model.
        calibration_meta: Metadata describing calibration statistics.
    """
    torch.backends.quantized.engine = backend
    model = copy.deepcopy(quantizable_model)
    model.eval()

    # 1. Module fusion
    if hasattr(model, "fuse_model"):
        model.fuse_model()

    # 2. Attach qconfig
    model.qconfig = quantization.get_default_qconfig(backend)

    # 3. Prepare model
    prepared_model = quantization.prepare(model, inplace=False)
    prepared_model.eval()

    # 4. Calibration loop
    num_calibrated_images = 0
    with torch.no_grad():
        for batch in calibration_loader:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            prepared_model(images)
            num_calibrated_images += images.size(0)

    # 5. Convert to quantized model
    quantized_model = quantization.convert(prepared_model, inplace=False)
    quantized_model.eval()

    calibration_meta = {
        "backend": backend,
        "calibrated_images_count": num_calibrated_images,
        "fused_modules": getattr(model, "fused", True),
    }

    return quantized_model, calibration_meta
