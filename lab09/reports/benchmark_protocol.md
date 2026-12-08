# Lab 9 Benchmark Protocol (Task 1)

This benchmark protocol is established **before** collecting any measurements, following Chapter 12.4 of *Machine Learning Systems* (Reddi) and the official Lab 9 specification.

## 1. Workload & Model
- **Model**: `BaselineCNN` (Fashion-MNIST CNN from Lab 7, `lab07/checkpoints/baseline_teacher.pt`, ~1.01M parameters, FP32).
- **ONNX Equivalent**: `lab08/checkpoints/baseline_fp32.onnx` (for Task 7).
- **Primary Workload (Task 2)**: Single-sample inference (`batch_size = 1`, input shape `(1, 1, 28, 28)`, FP32, `model.eval()`, `torch.inference_mode()`).
- **Scaling Workloads**:
  - Task 3: Batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]`.
  - Task 4: CPU thread counts `[1, 2, 4, 8, max]` (where `max = os.cpu_count()`).
  - Task 5: Dense matrix multiplication (`n in [128, 256, 512, 1024, 2048]`) and element-wise vector addition.
  - Task 6: One short training run (1 epoch on a deterministic subset or full train split) and one inference run tracked with CodeCarbon.
  - Task 7: PyTorch vs. ONNX Runtime single-sample (`batch_size = 1`) inference under identical protocol.

## 2. Metrics
- **Latency**: Per-iteration wall-clock time in milliseconds (ms), reported as:
  - `p50` (median), `p95`, `p99`, `mean`, `std`, `min`, `max`.
- **Throughput**: Samples per second (`samples / total_time_s`).
- **Speedup**: `T_1 / T_k` (for thread scaling, compared against ideal linear speedup `k`).
- **Roofline-style metrics**:
  - MatMul achieved FLOP/s: `2 * n^3 / time_s`.
  - Element-wise add achieved memory bandwidth: `3 * 4 * N / time_s` (bytes/s, for two FP32 reads + one FP32 write).
- **Energy & Carbon**: Estimated kWh and kgCO2eq via CodeCarbon.

## 3. Timing & Measurement Parameters
- **Timer**: `time.perf_counter()` (high-resolution monotonic wall-clock timer).
- **Warm-up**: `10` iterations (excluded from measured statistics; also recorded separately to observe cold-start effects).
- **Repetitions**: `100` measured iterations per configuration.
- **Random Seed**: `42` (`random`, `numpy`, `torch` all seeded with `42`).
- **Thread Restoration**: Save `torch.get_num_threads()` before Task 4 and restore it immediately after.

## 4. Controlled Conditions & Chapter 12.4 Benchmark Checklist
- **Hardware**: Apple MacBook Air M2, 8 GB unified memory, CPU only (no CUDA).
- **Power & Thermal**: Laptop plugged into AC power; unnecessary background applications closed to minimize OS scheduling jitter and thermal throttling.
- **Software Pinning**: Record exact Python, PyTorch, ONNX Runtime, NumPy, and macOS versions.
- **Fairness (Task 7)**: Same model weights, same input tensor(s), same batch size, same warm-up (10), same repetitions (100), same hardware conditions, and numerical agreement check (`max_abs_diff`, `allclose`).
- **Statistical Honesty**: Report distributions (p50/p95/p99), not just single-run or best-case numbers; explicitly state whether runtime differences exceed run-to-run variation.
