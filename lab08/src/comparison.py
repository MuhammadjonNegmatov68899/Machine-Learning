"""
Task 5: Combined Comparison Module.

Orchestrates evaluation across the 7 required model variants:
1. Baseline (FP32 BaselineCNN)
2. Pruned (Structured 25% Pruned BaselineCNN)
3. Distilled (StudentCNN FP32)
4. Dynamic quantization (Baseline Dynamic INT8)
5. Static quantization (Baseline Static INT8)
6. Pruned + quantization (Pruned 25% + Static INT8)
7. Distilled + quantization (Distilled Student + Static INT8)

Measures test accuracy, model size, CPU latency, compression ratio, and accuracy delta.
Generates CSV tables and diagnostic visualization plots.
"""

from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lab07.src.models import BaselineCNN, StudentCNN
from lab07.src.pruning import apply_structured_filter_pruning
from lab08.src.dynamic_quant import apply_dynamic_quantization, set_quantization_backend
from lab08.src.static_quant import (
    QuantizableBaselineCNN,
    QuantizableStudentCNN,
    build_stratified_calibration_subset,
    apply_static_quantization,
)
from lab08.src.benchmark import benchmark_cpu_latency, evaluate_accuracy, measure_model_size_mb


def prepare_seven_variants(
    baseline_checkpoint: Path,
    student_checkpoint: Path,
    calibration_loader: DataLoader,
    backend: str = "qnnpack",
) -> Dict[str, nn.Module]:
    """
    Instantiates and builds all seven variants ready for evaluation.
    """
    set_quantization_backend(backend)

    # 1. Baseline FP32
    b_ckpt = torch.load(baseline_checkpoint, map_location="cpu")
    b_state = b_ckpt["model_state_dict"] if "model_state_dict" in b_ckpt else b_ckpt
    baseline_model = BaselineCNN()
    baseline_model.load_state_dict(b_state)
    baseline_model.eval()

    # 2. Pruned FP32 (Structured 25% filter pruning)
    pruned_model = apply_structured_filter_pruning(baseline_model, pruning_ratio=0.25)
    pruned_model.eval()

    # 3. Distilled FP32
    s_ckpt = torch.load(student_checkpoint, map_location="cpu")
    s_state = s_ckpt["student_state_dict"] if "student_state_dict" in s_ckpt else (
        s_ckpt["model_state_dict"] if "model_state_dict" in s_ckpt else s_ckpt
    )
    distilled_model = StudentCNN()
    distilled_model.load_state_dict(s_state)
    distilled_model.eval()

    # 4. Dynamic Quantization (Baseline with Linear in INT8)
    dynamic_quant_model = apply_dynamic_quantization(
        baseline_model,
        backend=backend,
        target_modules={nn.Linear},
        dtype=torch.qint8,
    )

    # 5. Static Quantization (Baseline with Conv+ReLU & Linear+ReLU in INT8)
    q_base_raw = QuantizableBaselineCNN()
    q_base_raw.load_state_dict(b_state, strict=False)
    static_quant_model, _ = apply_static_quantization(
        q_base_raw,
        calibration_loader,
        backend=backend,
    )

    # 6. Pruned + Quantization (Structured Pruned 25% + Static INT8)
    q_pruned_raw = QuantizableBaselineCNN(
        c1=pruned_model.c1,
        c2=pruned_model.c2,
        c3=pruned_model.c3,
        c4=pruned_model.c4,
    )
    q_pruned_raw.load_state_dict(pruned_model.state_dict(), strict=False)
    pruned_quant_model, _ = apply_static_quantization(
        q_pruned_raw,
        calibration_loader,
        backend=backend,
    )

    # 7. Distilled + Quantization (StudentCNN + Static INT8)
    q_student_raw = QuantizableStudentCNN()
    q_student_raw.load_state_dict(s_state, strict=False)
    distilled_quant_model, _ = apply_static_quantization(
        q_student_raw,
        calibration_loader,
        backend=backend,
    )

    return {
        "1. Baseline (FP32)": baseline_model,
        "2. Pruned (Structured 25% FP32)": pruned_model,
        "3. Distilled (Student FP32)": distilled_model,
        "4. Dynamic Quantization (INT8)": dynamic_quant_model,
        "5. Static Quantization (INT8)": static_quant_model,
        "6. Pruned + Quantization (INT8)": pruned_quant_model,
        "7. Distilled + Quantization (INT8)": distilled_quant_model,
    }


def plot_accuracy_vs_latency(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Generates scatter plot of Accuracy vs CPU Latency with annotations.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6), dpi=300)

    # Distinct markers and colors for each variant
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    markers = ["o", "s", "^", "D", "v", "P", "*"]

    for idx, row in df.iterrows():
        name = row["Variant"]
        acc = row["Accuracy (%)"]
        lat = row["Mean Batch Latency (ms)"]
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]

        plt.scatter(lat, acc, color=c, marker=m, s=120, label=name, edgecolors="black", linewidths=1.2, zorder=5)
        # Position label text
        offset_y = 0.25 if idx % 2 == 0 else -0.35
        offset_x = 1.0
        plt.annotate(
            f"{name.split('.')[1].strip().split('(')[0].strip()}",
            (lat, acc),
            xytext=(lat + offset_x, acc + offset_y),
            fontsize=8,
            fontweight="semibold",
        )

    plt.title("Lab 8: Test Accuracy vs. CPU Inference Latency (Batch=128)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Mean CPU Latency per Batch (ms) [Lower is Better]", fontsize=11)
    plt.ylabel("Fashion-MNIST Test Accuracy (%) [Higher is Better]", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6, zorder=0)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_accuracy_vs_model_size(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Generates scatter plot of Accuracy vs Serialized Checkpoint Size with annotations.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6), dpi=300)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    markers = ["o", "s", "^", "D", "v", "P", "*"]

    size_col = "Serialized Checkpoint Size (MB)" if "Serialized Checkpoint Size (MB)" in df.columns else "Model Size (MB)"

    for idx, row in df.iterrows():
        name = row["Variant"]
        acc = row["Accuracy (%)"]
        size_mb = row[size_col]
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]

        plt.scatter(size_mb, acc, color=c, marker=m, s=120, label=name, edgecolors="black", linewidths=1.2, zorder=5)
        offset_y = 0.25 if idx % 2 == 0 else -0.35
        offset_x = 0.05
        plt.annotate(
            f"{name.split('.')[1].strip().split('(')[0].strip()} ({size_mb:.2f} MB)",
            (size_mb, acc),
            xytext=(size_mb + offset_x, acc + offset_y),
            fontsize=8,
            fontweight="semibold",
        )

    plt.title("Lab 8: Test Accuracy vs. Serialized Checkpoint Size (MB)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Serialized Checkpoint Size (MB) [Lower is Better]", fontsize=11)
    plt.ylabel("Fashion-MNIST Test Accuracy (%) [Higher is Better]", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6, zorder=0)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
