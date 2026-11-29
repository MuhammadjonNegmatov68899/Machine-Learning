"""
Task 5 Script: Combined Comparison of 7 Model Variants.
Evaluates accuracy, size, latency, compression ratio, and accuracy difference.
Outputs CSV comparison table and generates diagnostic plots:
- lab08/plots/accuracy_vs_latency.png
- lab08/plots/accuracy_vs_model_size.png
"""

import argparse
import json
from pathlib import Path
import sys
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab08.src.comparison import (
    prepare_seven_variants,
    plot_accuracy_vs_latency,
    plot_accuracy_vs_model_size,
)
from lab08.src.static_quant import build_stratified_calibration_subset
from lab08.src.benchmark import benchmark_cpu_latency, evaluate_accuracy, measure_model_size_mb
from lab07.src.dataset import get_fashion_mnist_dataloaders


def run_task5(
    baseline_checkpoint: Path,
    student_checkpoint: Path,
    output_dir: Path,
    plots_dir: Path,
    checkpoints_dir: Path,
    batch_size: int = 128,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print("[Task 5] Loading Fashion-MNIST datasets...")
    train_loader, _, test_loader = get_fashion_mnist_dataloaders(
        batch_size=50,
        test_batch_size=batch_size,
        num_workers=0,
    )

    # 500 representative calibration images
    calib_subset, _ = build_stratified_calibration_subset(train_loader.dataset, 500, 10, seed=42)
    calib_loader = DataLoader(calib_subset, batch_size=50, shuffle=False)

    print("[Task 5] Instantiating and preparing the 7 model variants...")
    variants_dict = prepare_seven_variants(
        baseline_checkpoint=baseline_checkpoint,
        student_checkpoint=student_checkpoint,
        calibration_loader=calib_loader,
        backend="qnnpack",
    )

    # Measure Baseline metrics first to serve as reference
    dummy_input = torch.randn(batch_size, 1, 28, 28)
    base_model = variants_dict["1. Baseline (FP32)"]
    print("  Evaluating Reference Baseline (FP32)...")
    base_acc, _, _ = evaluate_accuracy(base_model, test_loader)
    base_size_mb = measure_model_size_mb(base_model)
    base_lat = benchmark_cpu_latency(base_model, dummy_input)

    rows = []
    full_results = {}

    for name, model in variants_dict.items():
        print(f"  Evaluating {name}...")
        acc, corr, tot = evaluate_accuracy(model, test_loader)
        lat = benchmark_cpu_latency(model, dummy_input)
        size_mb = measure_model_size_mb(model)

        compression_ratio = round(base_size_mb / size_mb, 2) if size_mb > 0 else 1.0
        acc_diff = round(acc - base_acc, 2)

        engine = "PyTorch QNNPACK (CPU)" if "Quant" in name else "PyTorch Native ATen (CPU)"

        row = {
            "Variant": name,
            "Execution Engine": engine,
            "Accuracy (%)": acc,
            "Accuracy Diff (%)": acc_diff,
            "Serialized Checkpoint Size (MB)": size_mb,
            "Model Size (MB)": size_mb,
            "Compression Ratio": f"{compression_ratio}x",
            "Mean Batch Latency (ms)": lat["mean_batch_latency_ms"],
            "Mean Sample Latency (ms)": lat["mean_sample_latency_ms"],
            "Std Batch Latency (ms)": lat["std_batch_latency_ms"],
            "P95 Batch Latency (ms)": lat["p95_batch_latency_ms"],
            "Throughput (samples/s)": lat["throughput_samples_per_sec"],
        }
        rows.append(row)
        full_results[name] = {
            "execution_engine": engine,
            "accuracy": acc,
            "accuracy_diff_vs_baseline": acc_diff,
            "serialized_checkpoint_size_mb": size_mb,
            "size_mb": size_mb,
            "compression_ratio": compression_ratio,
            "latency": lat,
        }

    df = pd.DataFrame(rows)

    # Save CSV
    csv_path = output_dir / "quantization_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[Task 5] Saved comparison table to: {csv_path}")

    # Save JSON
    json_path = output_dir / "quantization_comparison.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)
    print(f"[Task 5] Saved full results JSON to: {json_path}")

    # Generate Plots
    lat_plot_path = plots_dir / "accuracy_vs_latency.png"
    plot_accuracy_vs_latency(df, lat_plot_path)
    print(f"[Task 5] Generated plot: {lat_plot_path}")

    size_plot_path = plots_dir / "accuracy_vs_model_size.png"
    plot_accuracy_vs_model_size(df, size_plot_path)
    print(f"[Task 5] Generated plot: {size_plot_path}")

    print("\n--- Task 5: 7-Variant Comparison Table ---")
    display_cols = [
        "Variant",
        "Accuracy (%)",
        "Accuracy Diff (%)",
        "Model Size (MB)",
        "Compression Ratio",
        "Mean Batch Latency (ms)",
        "Throughput (samples/s)",
    ]
    print(df[display_cols].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 5: Combined Comparison")
    parser.add_argument(
        "--baseline_checkpoint",
        type=Path,
        default=PROJECT_ROOT / "lab07" / "checkpoints" / "baseline_teacher.pt",
        help="Path to baseline teacher checkpoint",
    )
    parser.add_argument(
        "--student_checkpoint",
        type=Path,
        default=PROJECT_ROOT / "lab07" / "checkpoints" / "student_distilled.pt",
        help="Path to distilled student checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "lab08" / "results",
        help="Results output directory",
    )
    parser.add_argument(
        "--plots_dir",
        type=Path,
        default=PROJECT_ROOT / "lab08" / "plots",
        help="Plots output directory",
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=Path,
        default=PROJECT_ROOT / "lab08" / "checkpoints",
        help="Checkpoints output directory",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for benchmark",
    )
    args = parser.parse_args()
    run_task5(
        args.baseline_checkpoint,
        args.student_checkpoint,
        args.output_dir,
        args.plots_dir,
        args.checkpoints_dir,
        args.batch_size,
    )
