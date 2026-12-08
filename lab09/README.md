# Lab 9: Benchmarking and Acceleration Concepts

This directory contains the complete implementation, raw results, plots, tests, and reports for **Lab 9: Benchmarking and Acceleration Concepts** on Apple Silicon (MacBook Air M2, 8 GB RAM, CPU-only).

## Structure

- `src/` — Shared benchmarking, model/data loading, and plotting utilities.
- `scripts/` — Individual task scripts (`task2_latency.py` through `task7_onnx_vs_pytorch.py`) and the main runner (`run_all.py`).
- `results/` — Raw CSV and JSON benchmark outputs.
- `plots/` — Generated matplotlib charts.
- `reports/` — Written benchmark protocol (`benchmark_protocol.md`) and final report (`report.md`).
- `tests/` — Automated pytest suite (`test_lab09.py`).

## Dependencies

Uses the repository's `.venv` with:
- `torch` (2.3.1)
- `torchvision`
- `onnxruntime` (1.18.0)
- `numpy` (1.26.4)
- `matplotlib`
- `codecarbon` (2.4.2)
- `pytest`

Reuses the pre-trained `BaselineCNN` checkpoint from `lab07/checkpoints/baseline_teacher.pt`, the ONNX export from `lab08/checkpoints/baseline_fp32.onnx`, and Fashion-MNIST data from `lab03/data`.

## Reproduction

Run all Lab 9 experiments (Tasks 2–7) with a single command from the repository root:

```bash
.venv/bin/python lab09/scripts/run_all.py
```

Run automated tests:

```bash
.venv/bin/pytest lab09/tests/
```
