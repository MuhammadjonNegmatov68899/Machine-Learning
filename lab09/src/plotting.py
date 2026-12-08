"""Plotting utilities for Lab 9."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_latency_histogram(
    measured_ms: List[float],
    warmup_ms: List[float],
    stats: Dict[str, float],
    out_path: Path,
) -> None:
    """Plot single-sample latency histogram with percentile markers."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(measured_ms, bins=25, color="#4C72B0", edgecolor="white", alpha=0.85, label="Measured (n=100)")
    ax.axvline(stats["p50_ms"], color="#55A868", linestyle="--", linewidth=2, label=f"p50 = {stats['p50_ms']:.3f} ms")
    ax.axvline(stats["p95_ms"], color="#DD8452", linestyle="--", linewidth=2, label=f"p95 = {stats['p95_ms']:.3f} ms")
    ax.axvline(stats["p99_ms"], color="#C44E52", linestyle="--", linewidth=2, label=f"p99 = {stats['p99_ms']:.3f} ms")

    cold_first = warmup_ms[0] if warmup_ms else None
    title = "Task 2: Single-Sample Inference Latency Distribution (Fashion-MNIST CNN)"
    if cold_first is not None:
        title += f"\n(Cold-start 1st warmup = {cold_first:.3f} ms)"
    ax.set_title(title)
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_throughput_scaling(
    batch_sizes: List[int],
    throughputs: List[float],
    out_path: Path,
) -> None:
    """Plot throughput (samples/s) vs batch size."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(batch_sizes, throughputs, marker="o", linewidth=2, color="#4C72B0")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    for b, t in zip(batch_sizes, throughputs):
        ax.annotate(f"{t:.0f}", (b, t), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Task 3: Throughput Scaling vs. Batch Size (CPU)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (samples/s)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_thread_scaling(
    threads: List[int],
    speedups: List[float],
    out_path: Path,
) -> None:
    """Plot CPU thread speedup vs ideal linear speedup."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threads, speedups, marker="o", linewidth=2, color="#4C72B0", label="Measured Speedup")
    ax.plot(threads, threads, linestyle="--", linewidth=1.8, color="#C44E52", label="Ideal Linear Speedup")
    for t, s in zip(threads, speedups):
        ax.annotate(f"{s:.2f}x", (t, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Task 4: CPU Thread Scaling Speedup (Single-Sample Inference)")
    ax.set_xlabel("Number of PyTorch Intra-op Threads")
    ax.set_ylabel("Speedup (T_1 / T_k)")
    ax.set_xticks(threads)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roofline_experiment(
    matmul_sizes: List[int],
    matmul_gflops: List[float],
    add_gbps: float,
    out_path: Path,
) -> None:
    """Plot MatMul achieved GFLOP/s across sizes and annotate element-wise add bandwidth."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(matmul_sizes, matmul_gflops, marker="o", linewidth=2, color="#4C72B0", label="MatMul Achieved GFLOP/s")
    ax.set_xscale("log", base=2)
    ax.set_xticks(matmul_sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    for n, gf in zip(matmul_sizes, matmul_gflops):
        ax.annotate(f"{gf:.1f}", (n, gf), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title(f"Task 5: MatMul Achieved GFLOP/s vs. Matrix Size\n(Element-wise Add Bandwidth = {add_gbps:.2f} GB/s)")
    ax.set_xlabel("Matrix Dimension n (n x n)")
    ax.set_ylabel("Achieved Performance (GFLOP/s)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_runtime_comparison(
    pt_stats: Dict[str, float],
    ort_stats: Dict[str, float],
    out_path: Path,
) -> None:
    """Plot PyTorch vs ONNX Runtime p50/p95/p99 latency comparison."""
    metrics = ["p50_ms", "p95_ms", "p99_ms"]
    labels = ["p50", "p95", "p99"]
    pt_vals = [pt_stats[m] for m in metrics]
    ort_vals = [ort_stats[m] for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - width / 2, pt_vals, width, label="PyTorch (CPU)", color="#4C72B0")
    b2 = ax.bar(x + width / 2, ort_vals, width, label="ONNX Runtime (CPU)", color="#55A868")
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)
    ax.set_title("Task 7: PyTorch vs. ONNX Runtime Single-Sample Latency")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
