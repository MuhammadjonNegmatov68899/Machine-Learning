"""
Task 2 Script: Run Dynamic Quantization on Baseline CNN.
Measures test accuracy, serialized size, and CPU latency using qnnpack backend.
Inspects and documents converted vs unquantized layers.
"""

import argparse
import json
from pathlib import Path
import sys
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab08.src.dynamic_quant import (
    set_quantization_backend,
    apply_dynamic_quantization,
    inspect_model_quantization,
)
from lab08.src.benchmark import benchmark_cpu_latency, evaluate_accuracy, measure_model_size_mb
from lab07.src.models import BaselineCNN
from lab07.src.dataset import get_fashion_mnist_dataloaders


def run_task2(
    checkpoint_path: Path,
    output_dir: Path,
    checkpoints_dir: Path,
    batch_size: int = 128,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    backend = set_quantization_backend("qnnpack")
    print(f"[Task 2] Configured quantized backend: '{backend}'")

    print(f"[Task 2] Loading Baseline CNN from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    baseline_model = BaselineCNN()
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    baseline_model.load_state_dict(state_dict)
    baseline_model.eval()

    # Dataloaders
    print("[Task 2] Loading Fashion-MNIST test dataset...")
    _, _, test_loader = get_fashion_mnist_dataloaders(
        test_batch_size=batch_size,
        num_workers=0,
    )

    # Apply dynamic quantization
    print("[Task 2] Applying post-training dynamic quantization with {nn.Linear}...")
    dyn_model = apply_dynamic_quantization(
        baseline_model,
        backend=backend,
        target_modules={nn.Linear},
        dtype=torch.qint8,
    )

    # Inspect layers
    inspection = inspect_model_quantization(dyn_model)
    print("\n[Task 2] Layer Quantization Inspection:")
    print(f"  Total parameters: {inspection['total_parameters']:,}")
    print(f"  Quantized parameters: {inspection['quantized_parameters']:,} ({inspection['quantized_parameter_percent']}%)")
    print(f"  Unquantized parameters: {inspection['unquantized_parameters']:,}")
    print(f"  Conv2d layers quantized: {inspection['conv2d_quantized']} (Conv2d remains FP32 in PyTorch dynamic PTQ)")
    print(f"  Linear layers quantized: {inspection['linear_quantized']}")
    print("  Quantized layers:")
    for l in inspection["quantized_layers"]:
        print(f"    - {l['name']}: {l['type']} ({l['params']:,} params)")
    print("  Unquantized layers (sample):")
    for l in inspection["unquantized_layers"][:5]:
        print(f"    - {l['name']}: {l['type']} ({l['params']:,} params)")

    # Baseline evaluation
    print("\n[Task 2] Evaluating FP32 Baseline model...")
    base_acc, base_corr, base_tot = evaluate_accuracy(baseline_model, test_loader)
    dummy_input = torch.randn(batch_size, 1, 28, 28)
    base_lat = benchmark_cpu_latency(baseline_model, dummy_input)
    base_size_mb = measure_model_size_mb(baseline_model)

    # Dynamically quantized model evaluation
    print("[Task 2] Evaluating Dynamically Quantized model...")
    dyn_acc, dyn_corr, dyn_tot = evaluate_accuracy(dyn_model, test_loader)
    dyn_lat = benchmark_cpu_latency(dyn_model, dummy_input)

    # Save quantized checkpoint
    dyn_ckpt_path = checkpoints_dir / "baseline_dynamic_int8.pt"
    torch.save(dyn_model.state_dict(), dyn_ckpt_path)
    dyn_size_mb = measure_model_size_mb(dyn_model, dyn_ckpt_path, save_state_dict=True)
    print(f"[Task 2] Saved dynamic model state_dict to: {dyn_ckpt_path} ({dyn_size_mb:.4f} MB)")

    # Comparison summary
    comp_row = {
        "Model": "Dynamic Quantization (INT8)",
        "Backend": backend,
        "Accuracy (%)": dyn_acc,
        "Accuracy Drop (%)": round(base_acc - dyn_acc, 2),
        "Model Size (MB)": dyn_size_mb,
        "Compression Ratio": round(base_size_mb / dyn_size_mb, 2),
        "Mean Batch Latency (ms)": dyn_lat["mean_batch_latency_ms"],
        "Mean Sample Latency (ms)": dyn_lat["mean_sample_latency_ms"],
        "Throughput (samples/s)": dyn_lat["throughput_samples_per_sec"],
        "Quantized Layers": ", ".join(l["name"] for l in inspection["quantized_layers"]),
        "Unquantized Conv Layers": "conv1, conv2, conv3, conv4 (FP32)",
    }

    # Save JSON and CSV
    results_payload = {
        "backend": backend,
        "baseline": {
            "accuracy": base_acc,
            "size_mb": base_size_mb,
            "latency": base_lat,
        },
        "dynamic_quantized": {
            "accuracy": dyn_acc,
            "size_mb": dyn_size_mb,
            "latency": dyn_lat,
            "checkpoint": (
                str(dyn_ckpt_path.relative_to(PROJECT_ROOT))
                if dyn_ckpt_path.resolve().is_relative_to(PROJECT_ROOT.resolve())
                else str(dyn_ckpt_path)
            ),
        },
        "inspection": inspection,
    }

    json_path = output_dir / "dynamic_quantization_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    csv_path = output_dir / "dynamic_quantization_results.csv"
    pd.DataFrame([comp_row]).to_csv(csv_path, index=False)

    print("\n--- Task 2 Summary ---")
    print(f"  Backend: {backend}")
    print(f"  FP32 Baseline Accuracy: {base_acc:.2f}% | Latency: {base_lat['mean_batch_latency_ms']:.2f} ms | Size: {base_size_mb:.2f} MB")
    print(f"  Dynamic Quant Accuracy: {dyn_acc:.2f}% | Latency: {dyn_lat['mean_batch_latency_ms']:.2f} ms | Size: {dyn_size_mb:.2f} MB")
    print(f"  Accuracy Difference: {base_acc - dyn_acc:+.2f}%")
    print(f"  Size Reduction: {dyn_size_mb:.2f} MB vs {base_size_mb:.2f} MB")
    print(f"  Quantized Modules: {comp_row['Quantized Layers']}")
    print(f"  Saved results to: {csv_path} and {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2: Dynamic Quantization")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "lab07" / "checkpoints" / "baseline_teacher.pt",
        help="Path to baseline teacher checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "lab08" / "results",
        help="Results output directory",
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
        help="Batch size for evaluation",
    )
    args = parser.parse_args()
    run_task2(args.checkpoint, args.output_dir, args.checkpoints_dir, args.batch_size)
