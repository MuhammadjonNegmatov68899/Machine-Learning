# Lab 9: Benchmarking and Acceleration Concepts — Final Report

**Author:** Muhammadjon Negmatov (ID 68899)
**Course:** Machine Learning
**Assignment:** Lab 9 — Benchmarking and acceleration concepts (Reddi Ch. 11 §11.3–11.4, Ch. 12 §12.4–12.9, Ch. 18 §18.3)

---

## 1. Introduction and Objective

This lab applies systematic benchmarking methodology to a small convolutional network on CPU-only Apple Silicon hardware. The goal is not to produce the fastest possible numbers, but to collect **reproducible, honestly reported** measurements and to reason carefully about their limits:

1. Write a controlled benchmark protocol **before** measuring.
2. Report latency percentiles rather than single-run numbers.
3. Measure throughput scaling across batch sizes and CPU thread counts.
4. Classify workloads as compute-bound or memory-bound using roofline-style evidence.
5. Estimate energy and carbon with CodeCarbon and state why the values are estimates.
6. Compare PyTorch and ONNX Runtime under an identical protocol.

Every number in this report was produced by the scripts in `lab09/scripts/` and stored in `lab09/results/`. Where a statement is a direct measurement, a derived calculation, or a hypothesis, this is marked explicitly.

---

## 2. Hardware and Software Environment

Recorded automatically by `lab09/src/utils.py::get_env_metadata()` into `lab09/results/environment.json`:

| Item | Value |
| --- | --- |
| Device | Apple MacBook Air M2, 8 GB unified memory |
| OS | `macOS-27.2.1-arm64-arm-64bit` |
| CPU | Apple M2, 8 logical cores (`os.cpu_count() = 8`), reported by macOS as 4 performance + 4 efficiency cores |
| Compute | CPU only, `cuda_available = false` |
| Python | 3.11.8 |
| PyTorch | 2.3.1 (`torch_num_threads = 8`) |
| ONNX Runtime | 1.18.0 (`CPUExecutionProvider`) |
| NumPy | 1.26.4 |
| CodeCarbon | 2.4.2 |

**Model under test:** `BaselineCNN` from Lab 7 (`lab07/checkpoints/baseline_teacher.pt`), a Fashion-MNIST CNN with ~1.01M parameters in FP32. Its ONNX export (`lab08/checkpoints/baseline_fp32.onnx`) is used for Task 7. Input data comes from the Fashion-MNIST test split already present under `lab03/data/` (no re-download).

---

## 3. Task 1 — Benchmark Protocol

The protocol was written prior to measurement and is stored in [`benchmark_protocol.md`](benchmark_protocol.md). It specifies:

- **Workload:** single-sample inference (`batch_size = 1`, input `(1, 1, 28, 28)`, FP32, `model.eval()`, `torch.inference_mode()`).
- **Metrics:** `p50`, `p95`, `p99`, `mean`, `std`, `min`, `max` latency and throughput (samples/s).
- **Parameters:** warm-up `10`, repetitions `100`, seed `42`.
- **Controlled conditions:** laptop on AC power, background applications closed, high-resolution monotonic `time.perf_counter()` timing, recorded software versions.
- **Chapter 12.4 checklist:** workload definition, explicit warm-up, repetition count, percentile reporting, recorded environment, and stated limitations.

`benchmark_protocol.md` §5 documents the few places where the executed experiments differ in detail from the original plan (per-task repetition counts for the large matrix sizes, the handling of the duplicate `max` thread count). No deviation changes the meaning of the results.

---

## 4. Task 2 — Single-Sample Latency

**Method:** 10 warm-up iterations (excluded from statistics) followed by 100 measured iterations of one forward pass on one image.

Source: `results/task2_latency_summary.json`, `results/task2_latency_raw.csv` (columns `phase`, `iteration`, `latency_ms`, where `phase ∈ {warmup, measured}`).

| Metric | Value |
| --- | --- |
| p50 | 2.414 ms |
| p95 | 5.899 ms |
| p99 | 7.307 ms |
| Mean ± std | 2.688 ± 1.503 ms |
| Min / Max | 1.367 / 12.231 ms |
| Throughput (measured mean) | 371.99 samples/s |
| Cold-start (1st warm-up iteration) | 6.269 ms |
| Warm-up mean (all 10) | 2.228 ms |

![Task 2 latency histogram](../plots/task2_latency_histogram.png)

**Interpretation (hypothesis, not proven):** the first iteration is ~2.6× slower than the median, consistent with lazy kernel initialisation and cold memory/page caches. Because warm-up iterations are excluded from the percentile statistics, the reported `p50` describes steady-state behaviour. Tail values (`p99 = 7.307 ms`, `max = 12.231 ms`) are consistent with OS scheduling jitter on a shared desktop machine; per-run scheduling was not instrumented.

Note that this steady-state `p50` (2.414 ms) is higher than the `p50` recorded in Tasks 3, 4 and 7 (1.15–1.42 ms) for the same model and batch size. The tasks ran at different times and thermal/cache states were not controlled between runs, so these absolute latencies are not directly comparable; within-task comparisons are the meaningful ones.

---

## 5. Task 3 — Throughput Scaling

**Method:** for each batch size in `[1, 2, 4, 8, 16, 32, 64, 128]`, 10 warm-up and 100 measured iterations; throughput = `samples / total_measured_time`.

Source: `results/task3_throughput_scaling.csv`.

| Batch size | p50 (ms) | Mean (ms) | Throughput (samples/s) |
| --- | --- | --- | --- |
| 1 | 1.341 | 1.640 | 609.86 |
| 2 | 2.015 | 2.424 | 825.10 |
| 4 | 6.081 | 6.232 | 641.80 |
| 8 | 10.474 | 10.891 | 734.52 |
| 16 | 32.723 | 33.705 | 474.70 |
| 32 | 44.590 | 46.073 | 694.55 |
| 64 | 68.423 | 68.679 | **931.88** |
| 128 | 132.643 | 142.852 | 896.03 |

![Task 3 throughput scaling](../plots/task3_throughput_scaling.png)

**Observation:** throughput is highest at `batch_size = 64` (931.88 samples/s) and no longer improves at `batch_size = 128` (896.03 samples/s, −3.9%).

**Interpretation — cautious:** the curve is non-monotonic, with local dips at batch sizes 4 and 16. Possible explanations include memory-hierarchy effects (larger activation working sets), allocator behaviour and thread/task resource contention, plus general run-to-run noise. **These mechanisms were not directly measured** — no cache counters or memory-traffic profiling were collected in this experiment, so the drop at 128 is an *observed* plateau, not a proven cache-saturation effect. A dedicated profiling run would be required to attribute it.

---

## 6. Task 4 — CPU Thread Scaling

**Method:** PyTorch intra-op thread count varied over `[1, 2, 4, 8, max]`, `batch_size = 1`, warm-up 10, repetitions 100.

**How `max` is determined:** `max = os.cpu_count()` (8 on this machine). The candidate list `[1, 2, 4, 8, max]` is de-duplicated by `get_thread_counts()`, and since `max == 8` already appears in the list, the measured configurations are `[1, 2, 4, 8]` — four points, not five. The original value of `torch.get_num_threads()` is saved before the sweep and restored in a `finally` block; `results/task4_thread_scaling.json` records `original_threads_restored = 8`.

Source: `results/task4_thread_scaling.csv`.

| Threads | p50 (ms) | Mean (ms) | Throughput (samples/s) | Speedup `T_1/T_k` | Ideal linear |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.424 | 1.472 | 679.32 | 1.00× | 1.0× |
| 2 | 0.983 | 1.030 | 971.21 | **1.43×** | 2.0× |
| 4 | 0.881 | 1.057 | 946.09 | 1.39× | 4.0× |
| 8 | 1.456 | 1.835 | 544.95 | 0.80× | 8.0× |

Speedup is computed as `mean_ms(1 thread) / mean_ms(k threads)`; the ideal reference is the line `speedup = k`.

![Task 4 thread scaling](../plots/task4_thread_scaling.png)

**Interpretation (hypothesis):** speedup is far below linear and reverses beyond 2 threads. For a single-image forward pass the per-layer work is small, so thread dispatch and synchronisation overhead can dominate, and on M2 the heterogeneous P/E core mix (4 performance + 4 efficiency) can place workers on slower cores. The large `std` at 4 and 8 threads (0.50 ms and 1.08 ms vs 0.13 ms at 1 thread) suggests unstable scheduling rather than a clean scaling curve. These causes were not isolated experimentally.

---

## 7. Task 5 — Roofline-Style Experiment

**Method:** dense FP32 matrix multiplication for `n ∈ [128, 256, 512, 1024, 2048]`; element-wise FP32 addition of `N = 10,000,000` elements. Both used warm-up 10 and **repetitions 100**, i.e. the element-wise add uses the same repetition count as MatMul — no deviation to justify.

Derived metrics (as required by the assignment):
- MatMul: `GFLOP/s = 2·n³ / time_s`
- Element-wise add: `GB/s = 3·4·N / time_s` (two FP32 reads + one FP32 write)

Source: `results/task5_matmul_roofline.csv`, `results/task5_roofline_summary.json`.

### 7.1 Matrix multiplication

| n | Mean (ms) | p50 (ms) | GFLOP/s (mean) | GFLOP/s (p50) | Arithmetic intensity (FLOP/byte) |
| --- | --- | --- | --- | --- | --- |
| 128 | 0.0055 | 0.0054 | 766.21 | 774.30 | 21.33 |
| 256 | 0.0294 | 0.0303 | 1141.23 | 1108.47 | 42.67 |
| 512 | 0.2018 | 0.1942 | 1330.19 | **1382.35** | 85.33 |
| 1024 | 1.6449 | 1.5841 | 1305.53 | 1355.63 | 170.67 |
| 2048 | 15.4544 | 15.3265 | 1111.65 | 1120.92 | 341.33 |

### 7.2 Element-wise addition

| Metric | Value |
| --- | --- |
| N (elements) | 10,000,000 (40 MB per operand) |
| Mean / p50 | 2.119 ms / 2.042 ms |
| Achieved bandwidth (mean) | 56.63 GB/s |
| Achieved bandwidth (p50) | **58.77 GB/s** |
| Arithmetic intensity | 1/12 ≈ 0.083 FLOP/byte |

### 7.3 Published peak and classification

**Published peak used:** Apple's official M2 specification states **100 GB/s unified memory bandwidth**. Source: Apple, *MacBook Air (15-inch, M2, 2023) — Tech Specs*, https://support.apple.com/en-us/111346 (accessed 8 December 2026); corroborated by Apple Newsroom, *Apple unveils M2 with breakthrough performance and capabilities* (June 2022), https://www.apple.com/in/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities. **Apple does not publish an official CPU FP32 GFLOP/s peak**, so no FP32 ceiling is asserted here.

**Classification:**
- **MatMul, n ≥ 256: likely compute-bound.** Arithmetic intensity is high (42.7–341.3 FLOP/byte) and achieved throughput plateaus around 1.1–1.4 TFLOP/s. The apparent ceiling is a measured behavioural plateau; without an official FP32 peak or hardware counters it cannot be confirmed as the chip's compute limit.
- **Element-wise add: likely memory-bound.** Arithmetic intensity is 0.083 FLOP/byte, and the achieved 56.6–58.8 GB/s is well below the 100 GB/s figure.

**Limitations:** the 100 GB/s number is the *theoretical* unified-memory bandwidth of the SoC, shared between CPU, GPU and other blocks, and the marketing peak is measured under conditions we did not reproduce. **It is not a measured CPU-only DRAM bandwidth**, and our element-wise result therefore cannot be read as a fixed efficiency percentage of a hardware ceiling. No performance counters (cache misses, memory-controller traffic) were collected, and no library-specific acceleration (AMX, Accelerate, BLAS variant) was verified or assumed. The classification is therefore "roofline-style", based on intensity and observed plateaus rather than a closed-form roofline.

![Task 5 roofline experiment](../plots/task5_roofline.png)

---

## 8. Task 6 — Energy and Carbon Estimation

**Method:** two independent CodeCarbon (`2.4.2`, `tracking_mode = "process"`) runs, each with its own tracker instance and its own CSV output file:
- **Training:** 1 epoch over a deterministic subset of 4,096 training images, batch size 64, Adam, cross-entropy.
- **Inference:** 2,000 test images, batch size 1, forward pass only.

Source: `results/task6_carbon_summary.json`, `results/task6_codecarbon_train.csv`, `results/task6_codecarbon_infer.csv`. The script deletes both CSVs before starting, so the files currently in the repository come from the same run as the JSON summary (timestamps 2026-12-01T17:50:02 and 2026-12-01T17:50:06).

| Run | Samples | Wall time (s) | CPU power (W) | Energy (kWh) | Emissions (kgCO2eq) |
| --- | --- | --- | --- | --- | --- |
| Training | 4,096 | 17.17 | 10.0 (modelled) | 4.862e-05 | 3.079e-05 |
| Inference | 2,000 | 2.81 | 10.0 (modelled) | 7.852e-06 | 4.972e-06 |

**Why these are estimates (stated explicitly):**
1. **No direct power telemetry.** On macOS, accurate CPU power requires `sudo powermetrics`. Passwordless sudo was unavailable in this non-interactive environment (`codecarbon_powermetrics_available = false` in the summary JSON), so CodeCarbon fell back to its modelled constant CPU power (`default_cpu_power = 20 W` configured; 10.0 W reported for this workload), plus a heuristic RAM power estimate and 0.0 W GPU.
2. **Grid intensity is regional, not measured.** Emissions use IP-geolocated grid data for `Poland / mazovia` (CO₂ intensity varies by time of day and generation mix). The same joule of work could yield a different carbon value elsewhere or at another hour.
3. **Scope.** Only the process runtime is tracked; idle system power, display, and other processes are excluded.

**Reading the numbers:** training used ~6.2× the energy of the inference run while processing ~2× the samples, because backpropagation and the Adam update add compute and memory traffic per sample. Over a full product lifecycle, however, inference is typically run orders of magnitude more often than training, so aggregate inference energy can exceed training energy (Reddi Ch. 18, §18.3.4).

---

## 9. Task 7 — PyTorch vs. ONNX Runtime

**Method:** same weights, same input tensor, `batch_size = 1`, warm-up 10, repetitions 100, `intra_op_num_threads = torch.get_num_threads() = 8`, `CPUExecutionProvider`. Numerical agreement is checked on the same input before timing.

Source: `results/task7_runtime_comparison.csv`, `results/task7_runtime_comparison.json`.

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) | Mean ± std (ms) | Throughput (samples/s) |
| --- | --- | --- | --- | --- | --- |
| PyTorch (CPU) | 1.148 | 1.337 | 1.505 | 1.158 ± 0.096 | 863.43 |
| ONNX Runtime (CPU) | 3.496 | 7.327 | 10.168 | 3.950 ± 1.566 | 253.20 |

**Numerical agreement:** `max_abs_diff = 1.91e-6`, `np.allclose(rtol=1e-4, atol=1e-5) = True`.

**Run-to-run variation comparison:** mean difference `PyTorch − ONNX = −2.791 ms`; pooled standard deviation `1.109 ms`; Cohen's `d = 2.52`. As a **descriptive effect size**, the observed difference is about 2.5 pooled standard deviations, and `|mean_diff| > pooled_std` (flagged `exceeds_run_to_run_variation = true`).

**What this is and is not:** Cohen's *d* is an effect-size measure and an informal magnitude check against measured variability. It is **not** a significance test, and no hypothesis test was performed: the two timing samples come from the same process, machine and session in sequence, so they are not independent and a Welch's t-test would violate its assumptions. The honest statement is: *a large observed performance difference was measured, well outside the spread of the individual runs, with PyTorch faster for single-sample FP32 inference on this CPU.* The mechanism (e.g. per-call overhead or graph-execution cost in ONNX Runtime's CPU provider for this tiny model) was not profiled.

![Task 7 runtime comparison](../plots/task7_runtime_comparison.png)

---

## 10. Limitations

- **Single machine, single session.** No repetition across days, thermal states, or power profiles. Between-task absolute latencies differ by up to ~2× for identical work (see §4), which shows the environment is not fully controlled.
- **No hardware performance counters.** Cache behaviour, memory-controller traffic and frequency scaling were not measured; cache-related explanations in §5 and the roofline plateaus in §7 remain hypotheses.
- **No official CPU FP32 peak** for M2 exists publicly, so Task 5 is roofline-*style*, not a closed-form roofline.
- **Energy is modelled, not metered** (§8), and grid intensity is a regional assumption.
- **Statistics are descriptive.** Effect sizes and variability comparisons are reported; no formal hypothesis testing was performed or claimed.
- **Workload scope.** Only one small CNN on Fashion-MNIST, batch size 1 (except Task 3). Conclusions should not be generalised to larger models.

---

## 11. Conclusions

1. **Percentiles matter.** Steady-state median latency is ~1.4 ms in the scaling experiments and ~2.4 ms in the standalone latency run, with a 2.6× cold start and heavy tail spikes (`p99` up to 10 ms in Task 7) — single-run means would misrepresent the model.
2. **Throughput plateaus around batch 64** and does not improve at 128. The plateau is real; the cause is not established without profiling.
3. **Thread scaling is strongly sub-linear** and reverses beyond 2 threads (peak 1.43×), consistent with synchronisation overhead and P/E heterogeneity on a small single-sample workload.
4. **MatMul is likely compute-bound; element-wise add is likely memory-bound**, with add reaching ~59 GB/s against a 100 GB/s theoretical (non-CPU-specific) bandwidth figure.
5. **Energy estimates must be read as modelled values**, reported with the power-fallback and grid-intensity assumptions that produced them.
6. **ONNX Runtime is not automatically faster.** Under an identical protocol on this hardware, PyTorch was about 3.4× faster for single-sample FP32 inference; the difference is far outside run-to-run variation.

---

## 12. Reproduction

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r lab09/requirements.txt   # or: pip install -r requirements.txt

# prerequisites: lab07/checkpoints/baseline_teacher.pt,
#                lab08/checkpoints/baseline_fp32.onnx,
#                Fashion-MNIST under lab03/data/

.venv/bin/python lab09/scripts/run_all.py          # Tasks 2-7
.venv/bin/python lab09/scripts/task3_throughput.py # a single task
.venv/bin/pytest lab09/tests/ -v                   # validation only
```

Each script writes to `lab09/results/` and `lab09/plots/`, overwriting the previous run. The tests read the existing result files and never write to `results/` or `plots/`.

---

## 13. References

1. V. J. Reddi et al., *Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems* — Ch. 11 §11.3–11.4, Ch. 12 §12.4–12.9, Ch. 18 §18.3.4.
2. Lab 9 assignment, *Benchmarking and acceleration concepts* (course PDF, `Lab Manual_ Labs 09.pdf`).
3. Apple, *MacBook Air (15-inch, M2, 2023) — Tech Specs*, https://support.apple.com/en-us/111346 (accessed 2026-12-08).
4. Apple Newsroom, *Apple unveils M2 with breakthrough performance and capabilities*, June 2022, https://www.apple.com/in/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities (accessed 2026-12-08).
5. CodeCarbon documentation, https://mlco2.github.io/codecarbon/ (accessed 2026-12-08).
