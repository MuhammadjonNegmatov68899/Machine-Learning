"""
Task 1 Script: Run manual quantization on baseline CNN weight tensor.
Generates CSV and JSON reports comparing INT8, INT4, INT2 with per-tensor and per-channel scaling.
"""

import argparse
import json
from pathlib import Path
import sys
import pandas as pd
import torch

# Path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab08.src.manual_quant import analyze_weight_tensor
from lab07.src.models import BaselineCNN


def run_manual_quantization(
    checkpoint_path: Path,
    output_dir: Path,
    layer_name: str = "conv1.weight",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"[Task 1] Loading Baseline CNN checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = BaselineCNN()
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    # Extract target weight tensor
    target_param = None
    for name, param in model.named_parameters():
        if name == layer_name:
            target_param = param
            break

    if target_param is None:
        raise ValueError(f"Layer '{layer_name}' not found in model parameters.")

    print(f"[Task 1] Analyzing weight tensor: {layer_name} with shape {list(target_param.shape)}")
    analysis_results = analyze_weight_tensor(target_param, tensor_name=layer_name)

    # Format table for CSV and Markdown
    rows = []
    json_experiments = []

    for exp in analysis_results["experiments"]:
        row = {
            "Layer": layer_name,
            "Bit Width": exp["bit_width"],
            "Scaling Method": exp["scaling_method"],
            "qmax": exp["qmax"],
            "Scale (Mean)": exp["scale"],
            "Scale Min": exp["scale_stats"]["min"],
            "Scale Max": exp["scale_stats"]["max"],
            "MSE": exp["mse"],
            "MAE": exp["mae"],
            "Max Absolute Error": exp["max_ae"],
            "SQNR (dB)": exp["sqnr_db"],
            "Theoretical Compression": f"{32 // exp['bit_width']}x",
        }
        rows.append(row)

        json_exp = dict(exp)
        # Drop raw tensor objects from JSON serialization
        json_exp.pop("quantized_tensor", None)
        json_exp.pop("reconstructed_tensor", None)
        json_experiments.append(json_exp)

    df = pd.DataFrame(rows)

    csv_path = output_dir / "manual_quantization_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"[Task 1] Saved CSV results to: {csv_path}")

    json_payload = {
        "tensor_metadata": analysis_results["tensor_metadata"],
        "experiments": json_experiments,
    }
    json_path = output_dir / "manual_quantization_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)
    print(f"[Task 1] Saved JSON results to: {json_path}")

    # Also analyze fc1.weight as complementary comparison
    fc1_param = model.fc1.weight
    fc1_results = analyze_weight_tensor(fc1_param, tensor_name="fc1.weight")
    fc1_rows = []
    for exp in fc1_results["experiments"]:
        fc1_rows.append({
            "Layer": "fc1.weight",
            "Bit Width": exp["bit_width"],
            "Scaling Method": exp["scaling_method"],
            "qmax": exp["qmax"],
            "Scale (Mean)": exp["scale"],
            "Scale Min": exp["scale_stats"]["min"],
            "Scale Max": exp["scale_stats"]["max"],
            "MSE": exp["mse"],
            "MAE": exp["mae"],
            "Max Absolute Error": exp["max_ae"],
            "SQNR (dB)": exp["sqnr_db"],
            "Theoretical Compression": f"{32 // exp['bit_width']}x",
        })
    df_fc1 = pd.DataFrame(fc1_rows)
    df_fc1.to_csv(output_dir / "manual_quantization_fc1_results.csv", index=False)

    print("\n--- Task 1: Quantization Error Summary for conv1.weight ---")
    print(df[["Bit Width", "Scaling Method", "MSE", "MAE", "SQNR (dB)", "Theoretical Compression"]].to_string(index=False))

    print("\n--- Task 1: Quantization Error Summary for fc1.weight ---")
    print(df_fc1[["Bit Width", "Scaling Method", "MSE", "MAE", "SQNR (dB)", "Theoretical Compression"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: Manual Quantization")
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
        help="Output directory for results",
    )
    parser.add_argument(
        "--layer",
        type=str,
        default="conv1.weight",
        help="Target weight tensor name",
    )
    args = parser.parse_args()
    run_manual_quantization(args.checkpoint, args.output_dir, args.layer)
