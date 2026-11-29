"""
Master Runner Script for Lab 08: Quantization and Export.
Executes all tasks end-to-end:
- Task 1: Manual Quantization (INT8, INT4, INT2; per-tensor & per-channel)
- Task 2: Dynamic Quantization (qnnpack backend, Apple Silicon CPU)
- Task 3: Static Quantization (500 stratified images, fusion, convert)
- Task 4: ONNX Export & Equivalence Verification (<1e-4)
- Task 5: 7-Variant Comparison and Plots
- Task 6: Individual Project Milestone Export
"""

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab08.scripts.run_task1_manual_quant import run_manual_quantization
from lab08.scripts.run_task2_dynamic_quant import run_task2
from lab08.scripts.run_task3_static_quant import run_task3
from lab08.scripts.run_task4_onnx_export import run_task4
from lab08.scripts.run_task5_comparison import run_task5
from lab08.milestone.export_milestone import run_milestone_export


def main():
    parser = argparse.ArgumentParser(description="Run all Lab 8 experiments end-to-end")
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
    args = parser.parse_args()

    t_start = time.time()
    print("=" * 70)
    print("STARTING LAB 08: QUANTIZATION AND EXPORT PIPELINE")
    print("=" * 70)

    b_ckpt = PROJECT_ROOT / "lab07" / "checkpoints" / "baseline_teacher.pt"
    s_ckpt = PROJECT_ROOT / "lab07" / "checkpoints" / "student_distilled.pt"

    # Task 1
    print("\n>>> Running Task 1: Manual Quantization...")
    run_manual_quantization(b_ckpt, args.output_dir, layer_name="conv1.weight")

    # Task 2
    print("\n>>> Running Task 2: Dynamic Quantization...")
    run_task2(b_ckpt, args.output_dir, args.checkpoints_dir)

    # Task 3
    print("\n>>> Running Task 3: Static Quantization...")
    run_task3(b_ckpt, args.output_dir, args.checkpoints_dir, calibration_samples=500)

    # Task 4
    print("\n>>> Running Task 4: ONNX Export and Verification...")
    run_task4(b_ckpt, args.output_dir, args.checkpoints_dir, opset_version=14)

    # Task 5
    print("\n>>> Running Task 5: 7-Variant Combined Comparison...")
    run_task5(b_ckpt, s_ckpt, args.output_dir, args.plots_dir, args.checkpoints_dir)

    # Task 6
    print("\n>>> Running Task 6: Individual Project Milestone Export...")
    run_milestone_export()

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"LAB 08 PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS")
    print("=" * 70)


if __name__ == "__main__":
    main()
