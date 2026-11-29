"""
Tests for Task 3: Static Quantization.
"""

import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader
from lab08.src.static_quant import (
    QuantizableBaselineCNN,
    QuantizableStudentCNN,
    build_stratified_calibration_subset,
    apply_static_quantization,
)
from lab08.src.dynamic_quant import inspect_model_quantization


def test_stratified_calibration_subset():
    images = torch.randn(200, 1, 28, 28)
    # Balanced classes 0 to 9, 20 of each
    labels = torch.tensor([i % 10 for i in range(200)])
    ds = TensorDataset(images, labels)

    subset, class_counts = build_stratified_calibration_subset(ds, total_samples=50, num_classes=10)
    assert len(subset) == 50
    # Exactly 5 per class
    for c in range(10):
        assert class_counts[c] == 5


def test_quantizable_baseline_fusion():
    model = QuantizableBaselineCNN()
    model.eval()
    model.fuse_model()
    # Check that fused modules are in place
    assert hasattr(model, "conv1")
    assert isinstance(model.relu1, torch.nn.Identity)
    assert isinstance(model.relu2, torch.nn.Identity)


def test_static_quantization_pipeline(synthetic_dataloader):
    model = QuantizableBaselineCNN()
    model.eval()
    quant_model, meta = apply_static_quantization(model, synthetic_dataloader, backend="qnnpack")

    inspection = inspect_model_quantization(quant_model)
    assert inspection["conv2d_quantized"] is True
    assert inspection["linear_quantized"] is True
    assert inspection["quantized_parameter_percent"] > 99.0

    x = torch.randn(4, 1, 28, 28)
    out = quant_model(x)
    assert out.shape == (4, 10)
    assert not torch.isnan(out).any()


def test_quantizable_student_fusion_and_convert(synthetic_dataloader):
    student = QuantizableStudentCNN()
    student.eval()
    quant_student, _ = apply_static_quantization(student, synthetic_dataloader, backend="qnnpack")
    x = torch.randn(2, 1, 28, 28)
    out = quant_student(x)
    assert out.shape == (2, 10)
