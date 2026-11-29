"""
Benchmarking utilities for Lab 08:
Measures inference latency, throughput, memory, and serialized model size on CPU.
"""

from typing import Dict, Any, Tuple, Optional, Callable
import time
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def measure_model_size_mb(
    model: nn.Module,
    temp_path: Optional[Path] = None,
    save_state_dict: bool = True,
) -> float:
    """
    Measures serialized model file size in Megabytes (MB).
    """
    cleanup = False
    if temp_path is None:
        temp_path = Path("/tmp") / f"temp_model_size_{os.getpid()}_{time.time_ns()}.pt"
        cleanup = True

    temp_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if save_state_dict:
            try:
                torch.save(model.state_dict(), temp_path)
            except Exception:
                torch.save(model, temp_path)
        else:
            torch.save(model, temp_path)
        size_bytes = os.path.getsize(temp_path)
        size_mb = size_bytes / (1024.0 * 1024.0)
    finally:
        if cleanup and temp_path.exists():
            temp_path.unlink()

    return round(float(size_mb), 4)


def benchmark_cpu_latency(
    model: Any,
    input_tensor: torch.Tensor,
    warmup_runs: int = 10,
    benchmark_runs: int = 30,
    is_onnx: bool = False,
    ort_session: Any = None,
) -> Dict[str, float]:
    """
    Measures execution latency of PyTorch or ONNX model on CPU with high precision.

    Args:
        model: PyTorch nn.Module or None (if is_onnx=True).
        input_tensor: Input tensor matching input shape, e.g. (batch_size, 1, 28, 28).
        warmup_runs: Number of unmeasured warmup iterations.
        benchmark_runs: Number of timed benchmark iterations.
        is_onnx: True if benchmarking an ONNX Runtime InferenceSession.
        ort_session: InferenceSession instance if is_onnx=True.

    Returns:
        Dictionary of latency statistics (ms/batch, ms/sample, throughput).
    """
    batch_size = input_tensor.shape[0]

    if is_onnx:
        if ort_session is None:
            raise ValueError("ort_session must be provided when is_onnx=True")
        input_name = ort_session.get_inputs()[0].name
        np_input = input_tensor.cpu().numpy()

        def step():
            return ort_session.run(None, {input_name: np_input})
    else:
        model.eval()

        @torch.no_grad()
        def step():
            return model(input_tensor)

    # Warmup iterations
    for _ in range(warmup_runs):
        step()

    # Benchmark iterations
    latencies_ms = []
    for _ in range(benchmark_runs):
        start = time.perf_counter()
        step()
        end = time.perf_counter()
        latencies_ms.append((end - start) * 1000.0)

    latencies_ms = np.array(latencies_ms)
    mean_batch_ms = float(np.mean(latencies_ms))
    std_batch_ms = float(np.std(latencies_ms))
    p50_batch_ms = float(np.percentile(latencies_ms, 50))
    p95_batch_ms = float(np.percentile(latencies_ms, 95))
    p99_batch_ms = float(np.percentile(latencies_ms, 99))

    mean_sample_ms = float(mean_batch_ms / batch_size)
    throughput = float((batch_size * 1000.0) / mean_batch_ms) if mean_batch_ms > 0 else 0.0

    return {
        "batch_size": batch_size,
        "mean_batch_latency_ms": round(mean_batch_ms, 4),
        "std_batch_latency_ms": round(std_batch_ms, 4),
        "p50_batch_latency_ms": round(p50_batch_ms, 4),
        "p95_batch_latency_ms": round(p95_batch_ms, 4),
        "p99_batch_latency_ms": round(p99_batch_ms, 4),
        "mean_sample_latency_ms": round(mean_sample_ms, 4),
        "throughput_samples_per_sec": round(throughput, 2),
    }


def evaluate_accuracy(
    model: Any,
    data_loader: torch.utils.data.DataLoader,
    is_onnx: bool = False,
    ort_session: Any = None,
    max_samples: Optional[int] = None,
) -> Tuple[float, int, int]:
    """
    Evaluates top-1 accuracy on a PyTorch DataLoader using CPU inference.

    Returns:
        accuracy_percent: Top-1 accuracy percentage (0.0 to 100.0).
        correct: Number of correct predictions.
        total: Total number of evaluated samples.
    """
    if not is_onnx:
        model.eval()

    correct = 0
    total = 0

    if is_onnx:
        input_name = ort_session.get_inputs()[0].name
        for images, targets in data_loader:
            np_in = images.cpu().numpy()
            ort_out = ort_session.run(None, {input_name: np_in})[0]
            preds = np.argmax(ort_out, axis=1)
            correct += int(np.sum(preds == targets.numpy()))
            total += int(targets.size(0))
            if max_samples and total >= max_samples:
                break
    else:
        with torch.no_grad():
            for images, targets in data_loader:
                out = model(images)
                preds = out.argmax(dim=1)
                correct += int((preds == targets).sum().item())
                total += int(targets.size(0))
                if max_samples and total >= max_samples:
                    break

    acc = (correct / total) * 100.0 if total > 0 else 0.0
    return round(float(acc), 2), correct, total
