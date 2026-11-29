"""
Tests for Task 2: Dynamic Quantization.
"""

import pytest
import torch
import torch.nn as nn
from lab08.src.dynamic_quant import (
    set_quantization_backend,
    apply_dynamic_quantization,
    inspect_model_quantization,
)
from lab07.src.models import BaselineCNN


def test_quantization_backend_configuration():
    engine = set_quantization_backend("qnnpack")
    assert engine == "qnnpack"
    assert torch.backends.quantized.engine == "qnnpack"


def test_dynamic_quantization_inspection():
    model = BaselineCNN()
    dyn_model = apply_dynamic_quantization(model, backend="qnnpack", target_modules={nn.Linear})

    inspection = inspect_model_quantization(dyn_model)
    assert inspection["linear_quantized"] is True
    # In PyTorch native dynamic PTQ, Conv2d is NOT quantized
    assert inspection["conv2d_quantized"] is False
    assert inspection["quantized_layers_count"] >= 2
    assert inspection["unquantized_layers_count"] >= 4


def test_dynamic_model_forward():
    model = BaselineCNN()
    dyn_model = apply_dynamic_quantization(model, backend="qnnpack", target_modules={nn.Linear})
    x = torch.randn(4, 1, 28, 28)
    out = dyn_model(x)
    assert out.shape == (4, 10)
    assert not torch.isnan(out).any()
