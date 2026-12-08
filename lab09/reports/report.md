# Lab 9: Benchmarking and Acceleration Concepts — Final Report

## 1. Hardware & Software Environment
- **Device**: Apple MacBook Air M2 (8 GB unified memory, CPU-only, no CUDA)
- **OS**: `macOS-27.2.1-arm64-arm-64bit`
- **CPU**: Apple M2 (8 logical cores: 4 performance + 4 efficiency)
- **Python**: `3.11.8`
- **PyTorch**: `2.3.1` (default `torch_num_threads = 8`)
- **ONNX Runtime**: `1.18.0` (`CPUExecutionProvider`)
- **NumPy**: `1.26.4`
- **CodeCarbon**: `2.4.2`

---

## 2. Task 1 — Benchmark Protocol
The written benchmark protocol was created prior to measurement in `lab09/reports/benchmark_protocol.md`. It specifies:
- **Workload**: Single-sample inference for `BaselineCNN` (Fashion-MNIST, ~1.01M parameters, FP32).
- **Metrics**: Latency percentiles (`p50`, `p95`, `p99`, `mean`, `std`) and throughput (`samples/s`).
- **Parameters**: `warmup = 10`, `repetitions = 100`, `seed = 42`.
- **Controlled Conditions**: AC power plugged in, unnecessary background apps closed, `torch.inference_mode()`, `model.eval()`, high-resolution `time.perf_counter()` timing, and Chapter 12.4 checklist compliance.

---

## 3. Task 2 — Single-Sample Latency
Measured on `BaselineCNN` (`batch_size = 1`, `warmup = 10`, `repetitions = 100`):

| Metric | Value |
| --- | --- |
| **p50** | 2.414 ms |
| **p95** | 5.899 ms |
| **p99** | 7.307 ms |
| **Mean (± std)** | 2.688 ms (± 1.503 ms) |
| **Min / Max** | 1.367 ms / 12.231 ms |
| **Throughput** | 371.99 samples/s |
| **Cold-start (1st warmup)** | 6.269 ms |
| **Warmup mean** | 2.228 ms |

**Cold-start & Distribution**: The first warmup iteration (`6.269 ms`) is ~2.6× slower than the steady-state median (`2.414 ms`) due to lazy kernel/memory initialization and cache warming. Occasional tail spikes (`p99 = 7.307 ms`, `max = 12.231 ms`) reflect OS background scheduling on macOS.

![Task 2 Latency Histogram](../plots/task2_latency_histogram.png)

---

## 4. Task 3 — Throughput Scaling
Throughput was measured across batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]`:

| Batch Size | p50 (ms) | Mean (ms) | Throughput (samples/s) |
| --- | --- | --- | --- |
| 1 | 1.341 | 1.640 | 609.86 |
| 2 | 2.015 | 2.424 | 825.10 |
| 4 | 6.081 | 6.232 | 641.80 |
| 8 | 10.474 | 10.891 | 734.52 |
| 16 | 32.723 | 33.705 | 474.70 |
| 32 | 44.590 | 46.073 | 694.55 |
| 64 | 68.423 | 68.679 | 931.88 |
| 128 | 132.643 | 142.852 | 896.03 |

**Interpretation**: Throughput peaks at `batch_size = 64` (`931.88 samples/s`) and **stops improving** at `batch_size = 128` (`896.03 samples/s`), where larger activation tensors exceed L1/L2 cache capacity and increase memory-traffic/scheduling overhead.

![Task 3 Throughput Scaling](../plots/task3_throughput_scaling.png)

---

## 5. Task 4 — CPU Thread Scaling
Single-sample inference was benchmarked across `threads in [1, 2, 4, 8]` (`max = 8`), and `torch.set_num_threads(8)` was restored afterward:

| Threads | p50 (ms) | Mean (ms) | Throughput (samples/s) | Speedup vs. 1 Thread |
| --- | --- | --- | --- | --- |
| 1 | 1.424 | 1.472 | 679.32 | 1.00× |
| 2 | 0.983 | 1.030 | 971.21 | 1.43× |
| 4 | 0.881 | 1.057 | 946.09 | 1.39× |
| 8 | 1.456 | 1.835 | 544.95 | 0.80× |

**Interpretation**: Speedup is strongly sub-linear (peaking at `1.43×` for 2 threads, then degrading at 4 threads `1.39×` and 8 threads `0.80×`). For a small `batch_size = 1` CNN, thread synchronization/dispatch overhead outweighs parallel compute gains, and Apple M2's heterogeneous 4P+4E core architecture introduces scheduling imbalance beyond 4 threads.

![Task 4 Thread Scaling](../plots/task4_thread_scaling.png)

---

## 6. Task 5 — Roofline-Style Experiment
### Measurements
- **Matrix Multiplication (`C = A @ B`, FP32, `2*n^3 / time`, `repetitions = 100` for all sizes)**:

| Size `n` | Mean (ms) | p50 (ms) | Achieved GFLOP/s (Mean) | Achieved GFLOP/s (p50) | Arithmetic Intensity (FLOP/byte) |
| --- | --- | --- | --- | --- | --- |
| 128 | 0.0055 | 0.0054 | 766.21 | 774.30 | 21.33 |
| 256 | 0.0294 | 0.0303 | 1141.23 | 1108.47 | 42.67 |
| 512 | 0.2018 | 0.1942 | 1330.19 | 1382.35 | 85.33 |
| 1024 | 1.6449 | 1.5841 | 1305.53 | 1355.63 | 170.67 |
| 2048 | 15.4544 | 15.3265 | 1111.65 | 1120.92 | 341.33 |

- **Element-Wise Addition (`c = a + b`, `N = 10,000,000` FP32 elements, `3*4*N / time`, `repetitions = 100`)**:
  - Mean time: `2.119 ms` (`p50 = 2.042 ms`)
  - Achieved memory bandwidth: **56.63 GB/s** (mean), **58.77 GB/s** (p50)
  - Arithmetic intensity: `1 / 12 ≈ 0.083 FLOP/byte`

### Published Apple M2 Peak Specifications & Limitations
- **Published Peak**: Apple's official M2 specification reports **100 GB/s** unified memory bandwidth (LPDDR5). Apple does not publish an official CPU FP32 GFLOP/s peak.
- **Limitations**: Because Apple does not publish an official CPU FP32 compute peak and hardware performance counters (e.g., cache-miss counters) were not collected, we cannot construct an exact hardware roofline ceiling.
- **Classification**:
  - **Matrix Multiplication (`n >= 256`)**: **Compute-bound** (high arithmetic intensity `42.7–341.3 FLOP/byte`, achieving `1108.47–1382.35 GFLOP/s` p50).
  - **Element-Wise Addition**: **Memory-bound** (very low arithmetic intensity `0.083 FLOP/byte`, achieving `56.63 GB/s` mean / `58.77 GB/s` p50 — ~57–59% of the 100 GB/s unified memory bandwidth ceiling).

![Task 5 Roofline Experiment](../plots/task5_roofline.png)

---

## 7. Task 6 — Energy and Carbon Estimation
Tracked with CodeCarbon (`2.4.2`, `tracking_mode = "process"`, `region = Poland / mazovia`):

| Run | Samples | Wall Time (s) | Est. CPU Power (W) | Est. Energy (kWh) | Est. Emissions (kgCO2eq) |
| --- | --- | --- | --- | --- | --- |
| **Training** (1 epoch, batch=64) | 4,096 | 17.16 | 10.0 | 0.00004862 | 0.00003079 |
| **Inference** (batch=1) | 2,000 | 2.80 | 10.0 | 0.00000785 | 0.00000497 |

**Why These Are Estimates & Limitations**:
1. CodeCarbon does **not** perform laboratory-grade wall-outlet power measurement. On macOS without passwordless `sudo powermetrics`, it falls back to a modeled constant CPU power estimate (`10.0 W` reported by CodeCarbon with `default_cpu_power=20`, `0.0 W` GPU, and a heuristic RAM power estimate).
2. Carbon intensity (`kgCO2eq/kWh`) depends on regional grid assumptions (here, IP-geolocated to `Poland / mazovia`), which vary by time of day and energy mix.
3. **Training vs. Inference**: Training consumed ~6.2× more energy (`0.00004862 kWh` vs. `0.00000785 kWh`) for ~2× the samples because backpropagation, gradient computation, and Adam optimizer updates require substantially more compute and memory traffic than forward-only inference. However, in production, total lifecycle inference energy often exceeds training energy when a model serves millions of queries.

---

## 8. Task 7 — PyTorch vs. ONNX Runtime
Compared under identical protocol (`batch_size = 1`, `warmup = 10`, `repetitions = 100`, `threads = 8`, `CPUExecutionProvider`):

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) | Mean (± std) (ms) | Throughput (samples/s) |
| --- | --- | --- | --- | --- | --- |
| **PyTorch (CPU)** | 1.148 | 1.337 | 1.505 | 1.158 (± 0.096) | 863.43 |
| **ONNX Runtime (CPU)** | 3.496 | 7.327 | 10.168 | 3.950 (± 1.566) | 253.20 |

- **Numerical Agreement**: `max_abs_diff = 1.91e-6`, `allclose(rtol=1e-4, atol=1e-5) = True`.
- **Run-to-Run Variation Comparison**: Mean difference `PyTorch - ONNX Runtime = -2.791 ms` with pooled `std = 1.109 ms` (`Cohen's d = 2.5168`). As an effect-size / run-to-run variation comparison (rather than a formal hypothesis test), the observed difference exceeds typical run-to-run variation (`|mean_diff| > pooled_std`), with PyTorch faster than ONNX Runtime for single-sample FP32 inference on this Apple M2 CPU.

![Task 7 Runtime Comparison](../plots/task7_runtime_comparison.png)

---

## 9. Conclusions
- **Controlled protocols & percentiles** (`p50`, `p95`, `p99`) are essential: single-sample latency has a 2.6× cold-start penalty and occasional OS tail spikes.
- **Batching** improves throughput up to `batch_size = 64` (`931.88 samples/s`), after which cache pressure causes saturation (`896.03 samples/s` at `batch_size = 128`).
- **Thread scaling** on small single-sample CNNs is limited by synchronization overhead and heterogeneous P/E cores (`1.43×` peak at 2 threads).
- **Roofline analysis** cleanly separates compute-bound MatMul (`1382.35 GFLOP/s` p50 peak at `n = 512`) from memory-bound element-wise add (`56.63 GB/s` mean / `58.77 GB/s` p50).
- **ONNX Runtime is not automatically faster** than PyTorch on Apple Silicon CPU for `batch_size = 1`; empirical benchmarking under an identical protocol is required.
