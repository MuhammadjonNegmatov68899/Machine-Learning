# Lab 9 Benchmark Protocol (Task 1)

This benchmark protocol was established **before** collecting measurements, following Chapter 12 §12.4 of *Machine Learning Systems* (Reddi) and the official Lab 9 specification. It describes the workload, metrics, timing parameters, controlled conditions, and — in §5 — the deviations that occurred during execution, recorded honestly.

## 1. Workload & Model

- **Model**: `BaselineCNN` — the Fashion-MNIST CNN trained in Lab 7 (`lab07/checkpoints/baseline_teacher.pt`), ~1.01M parameters, FP32, loaded with `model.eval()`.
- **ONNX equivalent**: `lab08/checkpoints/baseline_fp32.onnx`, used only in Task 7.
- **Primary workload (Task 2)**: single-sample inference (`batch_size = 1`, input shape `(1, 1, 28, 28)`, FP32, `torch.inference_mode()`).
- **Scaling workloads**:
  - Task 3: batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]`.
  - Task 4: PyTorch intra-op thread counts `[1, 2, 4, 8, max]` where `max = os.cpu_count()` (de-duplicated, see §5.3).
  - Task 5: dense matrix multiplication for `n in [128, 256, 512, 1024, 2048]` and element-wise addition of `N = 10,000,000` FP32 elements.
  - Task 6: one training run (1 epoch over a 4,096-image subset, batch 64) and one inference run (2,000 images, batch 1), tracked with CodeCarbon.
  - Task 7: PyTorch vs. ONNX Runtime single-sample (`batch_size = 1`) inference under an identical protocol.
- **Input data**: Fashion-MNIST test split already present under `lab03/data/` (no re-download). Samples are selected deterministically by index `0..batch_size-1`.

## 2. Metrics

- **Latency**: per-iteration wall-clock time in milliseconds, reported as `p50`, `p95`, `p99`, `mean`, `std`, `min`, `max`.
- **Throughput**: `samples / total_measured_time` (samples/s).
- **Speedup (Task 4)**: `mean_ms(1 thread) / mean_ms(k threads)`, compared against the ideal linear reference `speedup = k`.
- **Roofline-style metrics (Task 5)**:
  - MatMul achieved performance: `2·n³ / time_s` (FLOP/s).
  - Element-wise add achieved bandwidth: `3·4·N / time_s` (bytes/s) — two FP32 reads plus one FP32 write.
  - Arithmetic intensity: MatMul `2n³ / (3·4·n²)` FLOP/byte; add `1/12` FLOP/byte.
- **Energy & carbon (Task 6)**: kWh and kgCO₂eq as reported by CodeCarbon.

## 3. Timing & Measurement Parameters

- **Timer**: `time.perf_counter()` (high-resolution monotonic wall clock).
- **Warm-up**: `10` iterations, executed first and **excluded** from the reported statistics; they are recorded separately to observe cold-start behaviour (Task 2).
- **Repetitions**: `100` measured iterations per configuration.
- **Random seed**: `42` for `random`, `numpy`, and `torch` (`set_seed()`), and for sample selection.
- **Thread restoration**: the value of `torch.get_num_threads()` is saved before the Task 4 sweep and restored in a `finally` block.

## 4. Controlled Conditions & Chapter 12.4 Benchmark Checklist

- **Hardware**: Apple MacBook Air M2, 8 GB unified memory, CPU only (no CUDA).
- **Power & thermal**: laptop on AC power; unnecessary background applications closed to reduce OS scheduling jitter.
- **Software pinning**: exact Python, PyTorch, ONNX Runtime, NumPy and macOS versions captured in `results/environment.json`.
- **Fairness (Task 7)**: same weights, same input tensor, same batch size, same warm-up (10), same repetitions (100), same thread count, same `CPUExecutionProvider`; a numerical agreement check (`max_abs_diff`, `allclose`) is run before timing.
- **Honest reporting**: distributions (`p50`/`p95`/`p99`) rather than single runs; explicit statement of whether a runtime difference exceeds run-to-run variation; all unmeasured mechanisms labelled as hypotheses.
- **Checklist coverage**: workload defined, warm-up stated, repetition count stated, percentiles reported, environment recorded, limitations stated.

## 5. Deviations and Clarifications Recorded After Execution

These are documented rather than hidden. None of them changes the meaning of a task's result.

### 5.1 Task 2 vs. Tasks 3/4/7 absolute latencies
Task 2 measured 2.414 ms `p50`; Tasks 3, 4 and 7 measured 1.15–1.42 ms for the same model, batch size and thread count in different sessions. Thermal state, background load and cache state were not controlled between sessions. Within-task comparisons remain valid; cross-task absolute values should not be compared directly. This is reported as a limitation in the final report.

### 5.2 Task 5 matrix sizes
Repetition count is `100` for all MatMul sizes and for the element-wise add — no deviation exists here. However, for `n = 128` the mean time (0.0055 ms) is close to the practical resolution of `perf_counter()` on this platform (typically ~0.1 µs per call, plus Python overhead), so the `n = 128` figure is reported but should be read as approximate.

### 5.3 Task 4 thread counts
`max = os.cpu_count() = 8` on this machine. Because `8` already appears in the explicit list `[1, 2, 4, 8]`, de-duplication leaves four measured points (`1, 2, 4, 8`) rather than five. The instruction to "remove duplicates only when max equals an already tested value" is satisfied; the report states this explicitly.

### 5.4 Task 6 power telemetry
Accurate CPU power on macOS requires `sudo powermetrics`. Passwordless sudo was unavailable in the non-interactive execution environment, so CodeCarbon used its modelled power fallback (`default_cpu_power = 20 W`, reporting 10.0 W for this workload) instead of hardware telemetry. CodeCarbon was **not** disabled; its estimates are reported with that assumption stated. See report §8.

### 5.5 Task 7 statistics
No hypothesis test is performed. Cohen's `d` is reported as a descriptive effect size alongside pooled standard deviation; the two timing samples are sequential runs in the same process, so a Welch's t-test would violate its independence assumption.

### 5.6 Task 5 published peak
The 100 GB/s figure is Apple's *theoretical unified-memory bandwidth* for the M2 SoC, not a measured CPU-only DRAM bandwidth, and Apple publishes no official CPU FP32 peak. Classification is therefore "roofline-style", based on arithmetic intensity and observed plateaus only.
