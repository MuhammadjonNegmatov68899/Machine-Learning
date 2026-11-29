"""
Task 4 Script: Run ONNX Export, Verification, and Benchmark.
- Exports FP32 baseline CNN to ONNX with opset 14.
- Checks ONNX graph integrity.
- Evaluates numerical agreement against PyTorch outputs within 1e-4 tolerance.
- Measures inference latency and serialized size of ONNX model with ONNX Runtime CPU.
- Conducts optional quantized ONNX exploration experiment.
"""

import argparse
import json
from pathlib import Path
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab08.src.onnx_export import (
    export_baseline_to_onnx,
    create_onnx_runtime_session,
    verify_numerical_equivalence,
)
from lab08.src.benchmark import benchmark_cpu_latency, evaluate_accuracy, measure_model_size_mb
from lab07.src.models import BaselineCNN
from lab07.src.dataset import get_fashion_mnist_dataloaders


def run_task4(
    checkpoint_path: Path,
    output_dir: Path,
    checkpoints_dir: Path,
    opset_version: int = 14,
    batch_size: int = 128,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Task 4] ONNX version: {onnx.__version__}")
    print(f"[Task 4] ONNX Runtime version: {ort.__version__}")
    print(f"[Task 4] Execution Providers: {ort.get_available_providers()}")

    # Load PyTorch baseline model
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Required Lab 7 checkpoint not found: {checkpoint_path}. "
            "Please ensure Lab 7 is present at the repository root (lab07/checkpoints/baseline_teacher.pt) "
            "or pass --checkpoint <path>."
        )
    print(f"[Task 4] Loading Baseline CNN from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model = BaselineCNN()
    model.load_state_dict(state_dict)
    model.eval()

    # Load test dataloader
    print("[Task 4] Loading Fashion-MNIST test dataset...")
    _, _, test_loader = get_fashion_mnist_dataloaders(
        test_batch_size=batch_size,
        num_workers=0,
    )

    # 1. Export FP32 model to ONNX
    onnx_file_path = checkpoints_dir / "baseline_fp32.onnx"
    print(f"[Task 4] Exporting FP32 Baseline CNN to ONNX (opset {opset_version})...")
    export_baseline_to_onnx(model, onnx_file_path, opset_version=opset_version)
    onnx_size_bytes = os.path.getsize(onnx_file_path)
    onnx_size_mb = round(onnx_size_bytes / (1024.0 * 1024.0), 4)
    print(f"[Task 4] Exported ONNX model saved to: {onnx_file_path} ({onnx_size_mb:.4f} MB)")

    # 2. Verify numerical equivalence on real test images
    print("[Task 4] Verifying numerical equivalence on real test dataset batch...")
    test_batch, _ = next(iter(test_loader))
    equiv_metrics = verify_numerical_equivalence(
        model,
        onnx_file_path,
        test_batch,
        atol=1e-4,
    )

    print("\n[Task 4] Numerical Equivalence Results:")
    print(f"  Max Absolute Difference: {equiv_metrics['max_abs_diff']:.8e}")
    print(f"  Mean Absolute Difference: {equiv_metrics['mean_abs_diff']:.8e}")
    print(f"  Within 1e-4 Tolerance: {equiv_metrics['within_tolerance']}")
    print(f"  Allclose Check Passed: {equiv_metrics['all_close']}")
    print(f"  Sample PyTorch Logits: {equiv_metrics['sample_pytorch_logits']}")
    print(f"  Sample ONNX Logits:    {equiv_metrics['sample_onnx_logits']}")

    assert equiv_metrics["within_tolerance"], (
        f"ONNX numerical difference {equiv_metrics['max_abs_diff']:.8e} exceeded 1e-4 threshold!"
    )

    # 3. Benchmark PyTorch vs ONNX Runtime CPU
    print("\n[Task 4] Benchmarking PyTorch CPU vs ONNX Runtime CPU...")
    ort_session = create_onnx_runtime_session(onnx_file_path)

    # Latency benchmark
    dummy_input = torch.randn(batch_size, 1, 28, 28)
    pt_lat = benchmark_cpu_latency(model, dummy_input)
    ort_lat = benchmark_cpu_latency(None, dummy_input, is_onnx=True, ort_session=ort_session)

    # Accuracy benchmark
    print("[Task 4] Evaluating ONNX Runtime test accuracy across 10,000 samples...")
    pt_acc, _, _ = evaluate_accuracy(model, test_loader)
    ort_acc, _, _ = evaluate_accuracy(None, test_loader, is_onnx=True, ort_session=ort_session)

    print(f"  PyTorch FP32 Accuracy:     {pt_acc:.2f}% | Latency: {pt_lat['mean_batch_latency_ms']:.2f} ms")
    print(f"  ONNX Runtime CPU Accuracy: {ort_acc:.2f}% | Latency: {ort_lat['mean_batch_latency_ms']:.2f} ms")
    print(f"  ONNX Speedup vs PyTorch:   {pt_lat['mean_batch_latency_ms'] / ort_lat['mean_batch_latency_ms']:.2f}x")

    # 4. Optional Quantized ONNX Experiment
    quantized_onnx_info = {}
    try:
        from onnxruntime.quantization import quantize_dynamic as ort_quantize_dynamic, QuantType

        quant_onnx_path = checkpoints_dir / "baseline_dynamic_int8.onnx"
        print("\n[Task 4] Running optional experiment: ONNX Runtime dynamic INT8 quantization...")
        ort_quantize_dynamic(
            model_input=str(onnx_file_path),
            model_output=str(quant_onnx_path),
            weight_type=QuantType.QInt8,
        )
        quant_onnx_size_mb = round(os.path.getsize(quant_onnx_path) / (1024.0 * 1024.0), 4)
        ort_quant_session = create_onnx_runtime_session(quant_onnx_path)
        ort_quant_lat = benchmark_cpu_latency(None, dummy_input, is_onnx=True, ort_session=ort_quant_session)
        ort_quant_acc, _, _ = evaluate_accuracy(None, test_loader, is_onnx=True, ort_session=ort_quant_session)

        rel_quant_path = (
            os.path.relpath(quant_onnx_path, PROJECT_ROOT)
            if quant_onnx_path.resolve().is_relative_to(PROJECT_ROOT.resolve())
            else str(quant_onnx_path)
        )
        quantized_onnx_info = {
            "status": "success",
            "model_path": rel_quant_path,
            "size_mb": quant_onnx_size_mb,
            "accuracy": ort_quant_acc,
            "latency": ort_quant_lat,
        }
        print(f"  Quantized ONNX Size: {quant_onnx_size_mb:.4f} MB (Compression: {onnx_size_mb / quant_onnx_size_mb:.2f}x)")
        print(f"  Quantized ONNX Accuracy: {ort_quant_acc:.2f}% | Latency: {ort_quant_lat['mean_batch_latency_ms']:.2f} ms")
    except Exception as e:
        quantized_onnx_info = {"status": "skipped_or_failed", "error": str(e)}
        print(f"[Task 4] Note on quantized ONNX experiment: {e}")

    # Build summary comparison table
    pt_size_mb = measure_model_size_mb(model)
    rows = [
        {
            "Framework / Engine": "PyTorch FP32 (CPU)",
            "Format": "PyTorch .pt",
            "Accuracy (%)": pt_acc,
            "Serialized Checkpoint Size (MB)": pt_size_mb,
            "Model Size (MB)": pt_size_mb,
            "Mean Batch Latency (ms)": pt_lat["mean_batch_latency_ms"],
            "Mean Sample Latency (ms)": pt_lat["mean_sample_latency_ms"],
            "Throughput (samples/s)": pt_lat["throughput_samples_per_sec"],
            "Max Abs Diff vs PyTorch": 0.0,
        },
        {
            "Framework / Engine": "ONNX Runtime FP32 (CPU)",
            "Format": "ONNX .onnx",
            "Accuracy (%)": ort_acc,
            "Serialized Checkpoint Size (MB)": onnx_size_mb,
            "Model Size (MB)": onnx_size_mb,
            "Mean Batch Latency (ms)": ort_lat["mean_batch_latency_ms"],
            "Mean Sample Latency (ms)": ort_lat["mean_sample_latency_ms"],
            "Throughput (samples/s)": ort_lat["throughput_samples_per_sec"],
            "Max Abs Diff vs PyTorch": equiv_metrics["max_abs_diff"],
        },
    ]

    if quantized_onnx_info.get("status") == "success":
        rows.append({
            "Framework / Engine": "ONNX Runtime INT8 Dynamic",
            "Format": "ONNX INT8 .onnx",
            "Accuracy (%)": quantized_onnx_info["accuracy"],
            "Serialized Checkpoint Size (MB)": quantized_onnx_info["size_mb"],
            "Model Size (MB)": quantized_onnx_info["size_mb"],
            "Mean Batch Latency (ms)": quantized_onnx_info["latency"]["mean_batch_latency_ms"],
            "Mean Sample Latency (ms)": quantized_onnx_info["latency"]["mean_sample_latency_ms"],
            "Throughput (samples/s)": quantized_onnx_info["latency"]["throughput_samples_per_sec"],
            "Max Abs Diff vs PyTorch": "N/A (Quantized INT8 vs FP32)",
        })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "onnx_export_results.csv"
    df.to_csv(csv_path, index=False)

    rel_onnx_path = (
        os.path.relpath(onnx_file_path, PROJECT_ROOT)
        if onnx_file_path.resolve().is_relative_to(PROJECT_ROOT.resolve())
        else str(onnx_file_path)
    )
    payload = {
        "opset_version": opset_version,
        "onnx_path": rel_onnx_path,
        "onnx_size_mb": onnx_size_mb,
        "numerical_equivalence": equiv_metrics,
        "pytorch_benchmarks": {"accuracy": pt_acc, "latency": pt_lat},
        "onnx_runtime_benchmarks": {"accuracy": ort_acc, "latency": ort_lat},
        "quantized_onnx_experiment": quantized_onnx_info,
    }

    json_path = output_dir / "onnx_export_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n--- Task 4 Summary ---")
    print(df.to_string(index=False))
    print(f"\nSaved results to: {csv_path} and {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 4: ONNX Export and Verification")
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
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for evaluation",
    )
    args = parser.parse_args()
    run_task4(
        args.checkpoint,
        args.output_dir,
        args.checkpoints_dir,
        args.opset,
        args.batch_size,
    )
