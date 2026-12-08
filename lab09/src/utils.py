"""Shared utilities for Lab 9 benchmarking and acceleration experiments."""

from __future__ import annotations

import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB09_ROOT = REPO_ROOT / "lab09"
RESULTS_DIR = LAB09_ROOT / "results"
PLOTS_DIR = LAB09_ROOT / "plots"
REPORTS_DIR = LAB09_ROOT / "reports"

DEFAULT_TORCH_CKPT = REPO_ROOT / "lab07" / "checkpoints" / "baseline_teacher.pt"
DEFAULT_ONNX_PATH = REPO_ROOT / "lab08" / "checkpoints" / "baseline_fp32.onnx"


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_env_metadata() -> Dict[str, Any]:
    """Collect hardware and software environment metadata."""
    import onnxruntime as ort

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "numpy_version": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }


def load_baseline_cnn(ckpt_path: Path = DEFAULT_TORCH_CKPT) -> torch.nn.Module:
    """Load the trained Lab 7 BaselineCNN in eval mode on CPU."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from lab07.src.models import BaselineCNN

    model = BaselineCNN()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_fashion_mnist_sample(batch_size: int = 1, seed: int = 42) -> torch.Tensor:
    """Load a deterministic batch of Fashion-MNIST test samples."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from lab07.src.dataset import resolve_data_dir
    from torchvision import datasets, transforms

    set_seed(seed)
    data_dir = resolve_data_dir(str(REPO_ROOT / "lab03" / "data"))
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    dataset = datasets.FashionMNIST(root=data_dir, train=False, download=False, transform=transform)
    xs = torch.stack([dataset[i][0] for i in range(batch_size)], dim=0)
    return xs


def summarize_latencies(latencies_ms: List[float], batch_size: int = 1) -> Dict[str, float]:
    """Compute latency percentiles (ms) and throughput (samples/s)."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    total_s = float(np.sum(arr)) / 1000.0
    throughput = (len(arr) * batch_size) / total_s if total_s > 0 else 0.0
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": mean_ms,
        "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "throughput_sps": float(throughput),
    }


def benchmark_callable(
    fn: Callable[[], Any],
    warmup: int = 10,
    repetitions: int = 100,
) -> Tuple[List[float], List[float]]:
    """Run warmup and measured iterations, returning (warmup_ms, measured_ms)."""
    warmup_ms: List[float] = []
    for _ in range(warmup):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        warmup_ms.append((t1 - t0) * 1000.0)

    measured_ms: List[float] = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        measured_ms.append((t1 - t0) * 1000.0)

    return warmup_ms, measured_ms
