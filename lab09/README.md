# Lab 9: Benchmarking and Acceleration Concepts

Comprehensive implementation, raw results, plots, tests and reports for **Lab 9: Benchmarking and acceleration concepts** on Apple Silicon (MacBook Air M2, 8 GB RAM, CPU only). It covers the seven tasks from the official assignment: a written benchmark protocol, single-sample latency percentiles, throughput scaling, CPU thread scaling, a roofline-style experiment, CodeCarbon energy/carbon estimation, and an honest PyTorch vs. ONNX Runtime comparison.

## Structure

- `src/` — Shared utilities (`utils.py`), plotting (`plotting.py`).
- `scripts/` — Per-task scripts (`task2_latency.py` → `task7_onnx_vs_pytorch.py`) and the main runner (`run_all.py`).
- `results/` — Raw CSV and JSON benchmark outputs (source of truth for the report).
- `plots/` — Generated matplotlib figures.
- `reports/` — `benchmark_protocol.md` (written before measuring) and `report.md` (final).
- `tests/` — Lightweight pytest validation (never overwrites official results).
- `requirements.txt` — Dependencies required to run Lab 9.

## Dependencies

Install into a virtual environment at the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r lab09/requirements.txt
```

`lab09/requirements.txt` pins the subset of the root `requirements.txt` that Lab 9 actually imports:

- `torch==2.3.1`, `torchvision==0.18.1`
- `onnxruntime==1.18.0`
- `numpy==1.26.4`, `matplotlib==3.9.0`
- `codecarbon==2.4.2`
- `pytest==8.2.2`

## Prerequisites (model artifacts and dataset)

Lab 9 does not train or download data itself. Before running, the following must already be present (all produced by earlier labs and excluded from re-generation here):

- `lab07/checkpoints/baseline_teacher.pt` — the trained `BaselineCNN` weights (used by Tasks 2–4, 6 inference, 7).
- `lab08/checkpoints/baseline_fp32.onnx` — the ONNX export (Task 7).
- Fashion-MNIST under `lab03/data/FashionMNIST/` (originally downloaded by Lab 3; `download=False` is used here).

All paths are resolved relative to the repository root by `lab09/src/utils.py`, so scripts work from anywhere in the repo. `download=False` is intentional: if the dataset or a checkpoint is missing, the run fails with a clear error rather than silently pulling or fabricating data.

If any artifact is missing, run the producing lab first (e.g. Lab 7 to create the checkpoint, Lab 8 to create the ONNX file, or download Fashion-MNIST in Lab 3) — container size is kept out of this repo on purpose.

## Reproduction

Run all Lab 9 experiments (Tasks 2–7) with a single command from the repository root:

```bash
.venv/bin/python lab09/scripts/run_all.py
```

Run an individual task (all accept the same warm-up/repetitions/seed defaults):

```bash
.venv/bin/python lab09/scripts/task2_latency.py
.venv/bin/python lab09/scripts/task3_throughput.py
.venv/bin/python lab09/scripts/task4_threads.py
.venv/bin/python lab09/scripts/task5_roofline.py
.venv/bin/python lab09/scripts/task6_carbon.py
.venv/bin/python lab09/scripts/task7_onnx_vs_pytorch.py
```

Run automated validation (reads `results/`, never writes there):

```bash
.venv/bin/pytest lab09/tests/ -v
```

## Notes

- Running any task script **overwrites** the matching file under `results/` and `plots/`. The committed results therefore correspond to the last committed run; the tests validate the committed files without modifying them.
- Task 6 requires OpenML-free local Fashion-MNIST data and, on macOS, falls back to CodeCarbon's modelled CPU power when passwordless `sudo powermetrics` is unavailable. See `report.md` §Task 6 for the assumptions.
