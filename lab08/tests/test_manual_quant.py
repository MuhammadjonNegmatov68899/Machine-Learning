"""
Tests for Task 1: Manual Symmetric Quantization and Reconstruction.
"""

import pytest
import torch
from lab08.src.manual_quant import (
    get_qmax,
    quantize_per_tensor,
    quantize_per_channel,
    calculate_quantization_metrics,
    analyze_weight_tensor,
)


def test_get_qmax():
    assert get_qmax(8) == 127
    assert get_qmax(4) == 7
    assert get_qmax(2) == 1
    with pytest.raises(ValueError):
        get_qmax(16)


def test_quantize_per_tensor_int8(synthetic_weight_tensor):
    q, scale, rec, mse = quantize_per_tensor(synthetic_weight_tensor, bit_width=8)
    qmax = 127

    # Check bounds
    assert torch.all(q >= -qmax)
    assert torch.all(q <= qmax)
    # Check scale
    expected_scale = torch.max(torch.abs(synthetic_weight_tensor)).item() / 127
    assert abs(scale - expected_scale) < 1e-6
    # Check reconstruction
    assert torch.allclose(rec, q * scale, atol=1e-6)
    # MSE should be small (< 1e-4 for normal distribution)
    assert mse < 1e-4


def test_quantize_per_channel_int8(synthetic_weight_tensor):
    q, scales, rec, mse = quantize_per_channel(synthetic_weight_tensor, bit_width=8, channel_dim=0)
    qmax = 127

    assert torch.all(q >= -qmax)
    assert torch.all(q <= qmax)
    assert scales.shape == (synthetic_weight_tensor.shape[0],)
    assert mse < 1e-4


def test_monotonic_bit_width_error(synthetic_weight_tensor):
    """Reconstruction error must increase as bit-width decreases: MSE(8) < MSE(4) < MSE(2)."""
    _, _, _, mse8 = quantize_per_tensor(synthetic_weight_tensor, bit_width=8)
    _, _, _, mse4 = quantize_per_tensor(synthetic_weight_tensor, bit_width=4)
    _, _, _, mse2 = quantize_per_tensor(synthetic_weight_tensor, bit_width=2)

    assert mse8 < mse4
    assert mse4 < mse2


def test_per_channel_vs_per_tensor(synthetic_weight_tensor):
    """
    On a tensor with varying channel magnitudes, per-channel scaling should achieve
    lower or equal MSE compared to per-tensor scaling.
    """
    # Scale first channel by 10x to create channel imbalance
    imbalanced = synthetic_weight_tensor.clone()
    imbalanced[0] *= 10.0

    _, _, _, mse_pt = quantize_per_tensor(imbalanced, bit_width=8)
    _, _, _, mse_pc = quantize_per_channel(imbalanced, bit_width=8, channel_dim=0)

    assert mse_pc < mse_pt


def test_zero_tensor_handling():
    zeros = torch.zeros(4, 4)
    q_pt, scale_pt, rec_pt, mse_pt = quantize_per_tensor(zeros, bit_width=8)
    assert mse_pt == 0.0
    assert torch.all(q_pt == 0)

    q_pc, scales_pc, rec_pc, mse_pc = quantize_per_channel(zeros, bit_width=8)
    assert mse_pc == 0.0
    assert torch.all(q_pc == 0)


def test_analyze_weight_tensor(synthetic_weight_tensor):
    res = analyze_weight_tensor(synthetic_weight_tensor, "test_tensor")
    assert "tensor_metadata" in res
    assert "experiments" in res
    assert len(res["experiments"]) == 6  # 3 bit-widths x 2 scaling methods
