"""
Task 4: ONNX Export and Numerical Equivalence Verification.

Exports the baseline FP32 CNN to ONNX using torch.onnx.export.
Validates ONNX graph structure with onnx.checker.
Executes inference with ONNX Runtime on CPU.
Verifies numerical agreement against PyTorch outputs within 1e-4 tolerance.
Measures ONNX Runtime CPU latency and serialized file size.
"""

from typing import Dict, Any, Tuple, Optional
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

from lab08.src.benchmark import benchmark_cpu_latency, evaluate_accuracy


def export_baseline_to_onnx(
    model: nn.Module,
    output_path: Path,
    opset_version: int = 14,
    input_shape: Tuple[int, ...] = (1, 1, 28, 28),
) -> Path:
    """
    Exports a PyTorch model to ONNX format with dynamic batch axis.
    Validates graph consistency with onnx.checker.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy_input = torch.randn(*input_shape, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    # Validate ONNX model
    onnx_proto = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_proto)
    return output_path


def create_onnx_runtime_session(onnx_path: Path) -> ort.InferenceSession:
    """
    Creates an ONNX Runtime InferenceSession configured for CPU execution.
    """
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return session


def verify_numerical_equivalence(
    pytorch_model: nn.Module,
    onnx_path: Path,
    test_inputs: torch.Tensor,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Compares PyTorch outputs with ONNX Runtime outputs on identical inputs.
    Verifies that max absolute difference is strictly within atol.
    """
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_out = pytorch_model(test_inputs).cpu().numpy()

    session = create_onnx_runtime_session(onnx_path)
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: test_inputs.cpu().numpy()})[0]

    abs_diff = np.abs(pytorch_out - ort_out)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    all_close = bool(np.allclose(pytorch_out, ort_out, atol=atol, rtol=rtol))

    return {
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "within_tolerance": bool(max_abs_diff <= atol),
        "all_close": all_close,
        "tolerance_threshold": atol,
        "sample_pytorch_logits": pytorch_out[0, :5].tolist(),
        "sample_onnx_logits": ort_out[0, :5].tolist(),
    }
