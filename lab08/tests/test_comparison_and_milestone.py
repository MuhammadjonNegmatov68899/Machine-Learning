"""
Tests for Task 5 Comparison and Task 6 Project Milestone.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import joblib


def test_comparison_csv_results(lab08_root):
    csv_path = lab08_root / "results" / "quantization_comparison.csv"
    assert csv_path.exists(), "quantization_comparison.csv not found"

    df = pd.read_csv(csv_path)
    assert len(df) == 7, f"Expected 7 variants, found {len(df)}"
    expected_cols = [
        "Variant",
        "Accuracy (%)",
        "Accuracy Diff (%)",
        "Serialized Checkpoint Size (MB)",
        "Compression Ratio",
        "Mean Batch Latency (ms)",
        "Throughput (samples/s)",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column {col}"


def test_comparison_plots_exist(lab08_root):
    lat_plot = lab08_root / "plots" / "accuracy_vs_latency.png"
    size_plot = lab08_root / "plots" / "accuracy_vs_model_size.png"
    assert lat_plot.exists(), "accuracy_vs_latency.png not found"
    assert size_plot.exists(), "accuracy_vs_model_size.png not found"
    assert lat_plot.stat().st_size > 1000
    assert size_plot.stat().st_size > 1000


def test_milestone_artifacts(lab08_root):
    milestone_dir = lab08_root / "milestone"
    assert (milestone_dir / "baseline_model.joblib").exists(), "Milestone baseline_model.joblib missing"
    assert (milestone_dir / "preprocessor.joblib").exists(), "Milestone preprocessor.joblib missing"
    assert (milestone_dir / "metrics.json").exists(), "Milestone metrics.json missing"
    assert (milestone_dir / "audit_report.md").exists(), "Milestone audit_report.md missing"

    with open(milestone_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "metrics" in metrics
    assert "accuracy" in metrics["metrics"]
    assert "f1_score" in metrics["metrics"]
    assert "roc_auc" in metrics["metrics"]
    assert metrics["metrics"]["accuracy"] > 0.85

    # Check model loads
    model = joblib.load(milestone_dir / "baseline_model.joblib")
    assert hasattr(model, "predict")
