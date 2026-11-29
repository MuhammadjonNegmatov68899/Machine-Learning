"""
Tests for Task 4: ONNX Export and Numerical Equivalence.
"""

import pytest
import os
from pathlib import Path
import torch
import numpy as np
import onnx
import onnxruntime as ort

from lab08.src.onnx_export import (
    export_baseline_to_onnx,
    create_onnx_runtime_session,
    verify_numerical_equivalence,
)
from lab07.src.models import BaselineCNN


def test_export_baseline_to_onnx(tmp_path):
    model = BaselineCNN()
    model.eval()
    onnx_file = tmp_path / "test_baseline.onnx"

    exported_path = export_baseline_to_onnx(model, onnx_file, opset_version=14)
    assert exported_path.exists()

    onnx_model = onnx.load(str(exported_path))
    onnx.checker.check_model(onnx_model)


def test_onnx_runtime_session_and_numerical_equivalence(tmp_path):
    model = BaselineCNN()
    model.eval()
    onnx_file = tmp_path / "test_baseline.onnx"
    export_baseline_to_onnx(model, onnx_file, opset_version=14)

    test_batch = torch.randn(8, 1, 28, 28)
    metrics = verify_numerical_equivalence(model, onnx_file, test_batch, atol=1e-4)

    assert metrics["within_tolerance"] is True
    assert metrics["all_close"] is True
    assert metrics["max_abs_diff"] < 1e-4


def test_task4_quantized_onnx_uses_quant_session():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_task4_onnx_export.py"
    source = script_path.read_text(encoding="utf-8")
    assert "ort_quant_lat = benchmark_cpu_latency(None, dummy_input, is_onnx=True, ort_session=ort_quant_session)" in source


def test_missing_lab7_checkpoint_raises_clear_error(tmp_path):
    from lab08.scripts.run_task4_onnx_export import run_task4

    missing_ckpt = tmp_path / "nonexistent_teacher.pt"
    with pytest.raises(FileNotFoundError, match="Required Lab 7 checkpoint not found"):
        run_task4(
            checkpoint_path=missing_ckpt,
            output_dir=tmp_path / "results",
            checkpoints_dir=tmp_path / "checkpoints",
        )


def test_no_machine_specific_paths_in_lab08():
    lab08_root = Path(__file__).resolve().parent.parent
    forbidden_prefix = "/Users/" + "itsnegmatov"
    for ext in ("*.md", "*.json", "*.py"):
        for file_path in lab08_root.rglob(ext):
            if "__pycache__" in file_path.parts:
                continue
            content = file_path.read_text(encoding="utf-8")
            assert forbidden_prefix not in content, f"Machine-specific path found in {file_path}"
            if file_path.suffix == ".md":
                assert "file://" not in content, f"Non-portable file:// link found in {file_path}"
