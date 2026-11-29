"""
Task 2: Dynamic Quantization Module.

Applies post-training dynamic quantization using PyTorch's native API on Apple Silicon (qnnpack backend).
Inspects converted layers, measures test accuracy, serialized size, and CPU latency.
"""

from typing import Dict, Any, List, Tuple, Optional
import os
from pathlib import Path
import copy
import torch
import torch.nn as nn
import torch.ao.quantization as quantization


def set_quantization_backend(backend: str = "qnnpack") -> str:
    """
    Configures PyTorch's quantized backend engine.
    Ensures 'qnnpack' is activated for ARM / Apple Silicon execution.
    """
    supported = torch.backends.quantized.supported_engines
    if backend not in supported:
        raise ValueError(
            f"Backend '{backend}' is not supported in this PyTorch build. Supported engines: {supported}"
        )
    torch.backends.quantized.engine = backend
    return torch.backends.quantized.engine


def apply_dynamic_quantization(
    model: nn.Module,
    backend: str = "qnnpack",
    target_modules: Optional[set] = None,
    dtype: torch.dtype = torch.qint8,
) -> nn.Module:
    """
    Applies post-training dynamic quantization to the model.

    Args:
        model: Floating point PyTorch model.
        backend: Quantized execution engine ('qnnpack').
        target_modules: Set of module types to quantize (defaults to {nn.Linear}).
        dtype: Target integer quantized type (torch.qint8).

    Returns:
        quantized_model: Dynamically quantized model.
    """
    set_quantization_backend(backend)

    if target_modules is None:
        target_modules = {nn.Linear}

    model_to_quant = copy.deepcopy(model)
    model_to_quant.eval()

    quantized_model = quantization.quantize_dynamic(
        model_to_quant,
        qconfig_spec=target_modules,
        dtype=dtype,
    )
    quantized_model.eval()
    return quantized_model


def inspect_model_quantization(model: nn.Module) -> Dict[str, Any]:
    """
    Inspects model layers and reports which layers were quantized vs left in floating point.
    Calculates parameter breakdown and quantized coverage percentage.
    """
    quantized_layers = []
    unquantized_layers = []

    total_params = 0
    quantized_params = 0
    unquantized_params = 0

    for name, module in model.named_modules():
        # Only inspect leaf modules
        if len(list(module.children())) == 0:
            mod_class_name = module.__class__.__name__
            mod_type_str = str(type(module))

            # Determine if module is quantized
            is_quantized = (
                "quantized" in mod_type_str.lower()
                or "dynamic" in mod_type_str.lower()
            )

            # Count params
            mod_params = sum(p.numel() for p in module.parameters())
            # For dynamically quantized linear, weight may be accessed via _weight_bias() or weight()
            if is_quantized and mod_params == 0:
                if hasattr(module, "_packed_params"):
                    try:
                        # Extract unpacked weight
                        w, b = module._weight_bias()
                        mod_params = w.numel() + (b.numel() if b is not None else 0)
                    except Exception:
                        pass
                elif hasattr(module, "weight"):
                    try:
                        mod_params = module.weight().numel()
                    except Exception:
                        pass

            layer_info = {
                "name": name,
                "type": mod_class_name,
                "full_type": mod_type_str,
                "params": mod_params,
                "is_quantized": is_quantized,
            }

            if is_quantized:
                quantized_layers.append(layer_info)
                quantized_params += mod_params
            else:
                unquantized_layers.append(layer_info)
                unquantized_params += mod_params

            total_params += mod_params

    quant_pct = (quantized_params / total_params * 100.0) if total_params > 0 else 0.0

    return {
        "total_parameters": total_params,
        "quantized_parameters": quantized_params,
        "unquantized_parameters": unquantized_params,
        "quantized_parameter_percent": round(quant_pct, 2),
        "quantized_layers_count": len(quantized_layers),
        "unquantized_layers_count": len(unquantized_layers),
        "quantized_layers": quantized_layers,
        "unquantized_layers": unquantized_layers,
        "conv2d_quantized": any("conv" in l["name"].lower() for l in quantized_layers),
        "linear_quantized": any("fc" in l["name"].lower() or "linear" in l["name"].lower() for l in quantized_layers),
    }
