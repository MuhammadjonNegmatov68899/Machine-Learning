"""
Task 1: Manual Symmetric Quantization and Reconstruction.

Implements symmetric uniform quantization and dequantization for INT8, INT4, INT2
with zero_point = 0 and scale = max(abs(W)) / qmax.
Supports both per-tensor and per-channel scaling strategies.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn


def get_qmax(bit_width: int) -> int:
    """
    Returns symmetric maximum integer value qmax for a given signed bit-width.
    INT8: 2^(8-1) - 1 = 127
    INT4: 2^(4-1) - 1 = 7
    INT2: 2^(2-1) - 1 = 1
    """
    if bit_width not in [8, 4, 2]:
        raise ValueError(f"Unsupported bit_width {bit_width}. Expected one of [8, 4, 2].")
    return (1 << (bit_width - 1)) - 1


def quantize_per_tensor(
    tensor: torch.Tensor,
    bit_width: int = 8,
) -> Tuple[torch.Tensor, float, torch.Tensor, float]:
    """
    Applies symmetric per-tensor uniform quantization.

    Args:
        tensor: Original floating-point weights tensor (FP32).
        bit_width: Quantization bit-width (8, 4, or 2).

    Returns:
        quantized: Tensor of integer quantized values clamped to [-qmax, qmax].
        scale: Computed scalar scale factor (max(abs(W)) / qmax).
        reconstructed: Dequantized floating-point tensor (quantized * scale).
        mse: Mean Squared Error between original and reconstructed tensor.
    """
    qmax = get_qmax(bit_width)
    qmin = -qmax

    w = tensor.detach().clone().float()
    max_abs = torch.max(torch.abs(w)).item()

    if max_abs == 0.0:
        scale = 1.0
    else:
        scale = float(max_abs / qmax)

    # Quantize: q = clamp(round(w / scale), qmin, qmax)
    scaled = w / scale
    quantized = torch.clamp(torch.round(scaled), min=qmin, max=qmax)

    # Dequantize (reconstruct): w_rec = q * scale
    reconstructed = quantized * scale

    # Calculate MSE
    mse = float(torch.mean((w - reconstructed) ** 2).item())

    return quantized, scale, reconstructed, mse


def quantize_per_channel(
    tensor: torch.Tensor,
    bit_width: int = 8,
    channel_dim: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Applies symmetric per-channel uniform quantization along channel_dim (typically output channel).

    Args:
        tensor: Original floating-point weights tensor (FP32).
        bit_width: Quantization bit-width (8, 4, or 2).
        channel_dim: Dimension index representing individual channels (default: 0).

    Returns:
        quantized: Tensor of integer quantized values clamped to [-qmax, qmax].
        scales: 1D tensor of per-channel scale factors of shape (num_channels,).
        reconstructed: Dequantized floating-point tensor.
        mse: Mean Squared Error between original and reconstructed tensor.
    """
    qmax = get_qmax(bit_width)
    qmin = -qmax

    w = tensor.detach().clone().float()
    num_channels = w.shape[channel_dim]

    # Prepare shape for broadcasting scales across dimensions
    scale_shape = [1] * w.ndim
    scale_shape[channel_dim] = num_channels

    # Compute max(abs(W_c)) per channel
    # Permute channel_dim to front, flatten rest, and find max
    permuted = w.transpose(0, channel_dim)
    flattened = permuted.contiguous().view(num_channels, -1)
    channel_max_abs = torch.max(torch.abs(flattened), dim=1)[0]

    # Compute per-channel scales with zero safety
    channel_scales = torch.where(
        channel_max_abs == 0.0,
        torch.tensor(1.0, dtype=w.dtype, device=w.device),
        channel_max_abs / qmax,
    )

    scales_broadcast = channel_scales.view(scale_shape)

    # Quantize
    scaled = w / scales_broadcast
    quantized = torch.clamp(torch.round(scaled), min=qmin, max=qmax)

    # Dequantize (reconstruct)
    reconstructed = quantized * scales_broadcast

    # Calculate overall MSE
    mse = float(torch.mean((w - reconstructed) ** 2).item())

    return quantized, channel_scales, reconstructed, mse


def calculate_quantization_metrics(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
) -> Dict[str, float]:
    """
    Calculates statistical error metrics between original and reconstructed tensors.
    """
    diff = original.detach().float() - reconstructed.detach().float()
    mse = float(torch.mean(diff ** 2).item())
    mae = float(torch.mean(torch.abs(diff)).item())
    max_ae = float(torch.max(torch.abs(diff)).item())
    orig_power = float(torch.mean(original ** 2).item())

    # Signal-to-Quantization-Noise Ratio (SQNR in dB)
    if mse > 0.0 and orig_power > 0.0:
        sqnr_db = float(10.0 * np.log10(orig_power / mse))
    elif mse == 0.0:
        sqnr_db = float("inf")
    else:
        sqnr_db = 0.0

    return {
        "mse": mse,
        "mae": mae,
        "max_ae": max_ae,
        "sqnr_db": sqnr_db,
    }


def analyze_weight_tensor(
    tensor: torch.Tensor,
    tensor_name: str = "conv1.weight",
    bit_widths: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Executes full manual quantization analysis across specified bit-widths
    for both per-tensor and per-channel scaling.

    Returns structured dictionary containing all raw results and comparisons.
    """
    if bit_widths is None:
        bit_widths = [8, 4, 2]

    w = tensor.detach().float()
    w_stats = {
        "name": tensor_name,
        "shape": list(w.shape),
        "numel": int(w.numel()),
        "min": float(torch.min(w).item()),
        "max": float(torch.max(w).item()),
        "mean": float(torch.mean(w).item()),
        "std": float(torch.std(w).item()),
        "max_abs": float(torch.max(torch.abs(w)).item()),
    }

    results: Dict[str, Any] = {
        "tensor_metadata": w_stats,
        "experiments": [],
    }

    for b in bit_widths:
        # 1. Per-tensor
        q_pt, scale_pt, rec_pt, mse_pt = quantize_per_tensor(w, bit_width=b)
        metrics_pt = calculate_quantization_metrics(w, rec_pt)
        results["experiments"].append({
            "bit_width": b,
            "scaling_method": "per-tensor",
            "qmax": get_qmax(b),
            "scale": scale_pt,
            "scale_stats": {
                "min": scale_pt,
                "max": scale_pt,
                "mean": scale_pt,
            },
            "mse": metrics_pt["mse"],
            "mae": metrics_pt["mae"],
            "max_ae": metrics_pt["max_ae"],
            "sqnr_db": metrics_pt["sqnr_db"],
            "quantized_sample": q_pt.flatten()[:10].tolist(),
            "reconstructed_sample": rec_pt.flatten()[:10].tolist(),
            "quantized_tensor": q_pt,
            "reconstructed_tensor": rec_pt,
        })

        # 2. Per-channel
        q_pc, scales_pc, rec_pc, mse_pc = quantize_per_channel(w, bit_width=b, channel_dim=0)
        metrics_pc = calculate_quantization_metrics(w, rec_pc)
        results["experiments"].append({
            "bit_width": b,
            "scaling_method": "per-channel",
            "qmax": get_qmax(b),
            "scale": float(torch.mean(scales_pc).item()),
            "scale_stats": {
                "min": float(torch.min(scales_pc).item()),
                "max": float(torch.max(scales_pc).item()),
                "mean": float(torch.mean(scales_pc).item()),
                "std": float(torch.std(scales_pc).item()),
            },
            "mse": metrics_pc["mse"],
            "mae": metrics_pc["mae"],
            "max_ae": metrics_pc["max_ae"],
            "sqnr_db": metrics_pc["sqnr_db"],
            "quantized_sample": q_pc.flatten()[:10].tolist(),
            "reconstructed_sample": rec_pc.flatten()[:10].tolist(),
            "quantized_tensor": q_pc,
            "reconstructed_tensor": rec_pc,
        })

    return results
