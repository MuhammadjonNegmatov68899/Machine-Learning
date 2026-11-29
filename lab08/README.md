# Machine Learning Lab 08: Quantization and Export

Comprehensive implementation of post-training quantization, manual fixed-point analysis, ONNX graph export, numerical equivalence validation, cross-variant benchmarking, and project milestone integration.

---

## 1. Overview & Objectives

In accordance with **Lab Manual 08** and course reading (*Reddi, Chapter 10: Model Optimizations*), this project delivers:
1. **Task 1: Manual Symmetric Quantization (20 pts)**: Mathematical implementation of uniform symmetric quantization for INT8, INT4, and INT2 using both per-tensor and per-channel scaling strategies.
2. **Task 2: Dynamic Quantization (20 pts)**: Post-training dynamic quantization using PyTorch's native API configured with the `qnnpack` backend on Apple Silicon CPU. Detailed inspection of converted vs unquantized layers.
3. **Task 3: Static Quantization (20 pts)**: Post-training static quantization (PTQ) with layer fusion (`Conv2d+ReLU`, `Linear+ReLU`) calibrated on exactly 500 stratified training images.
4. **Task 4: ONNX Export & Verification (20 pts)**: Exporting the baseline FP32 model to ONNX (opset 14), validating graph structure, and verifying numerical equivalence against PyTorch outputs within $10^{-4}$ tolerance.
5. **Task 5: Combined 7-Variant Comparison (20 pts)**: Comprehensive benchmarking of 7 model variants (Baseline, Pruned, Distilled, Dynamic Quant, Static Quant, Pruned+Quant, Distilled+Quant) with CSV tables, diagnostic plots, and deployment tier analysis (Cloud, Edge, Mobile, TinyML).
6. **Task 6: Individual Project Milestone (15 pts)**: Full audit of the Lab 4 project data pipeline, authentic regeneration of the baseline Logistic Regression model (`baseline_model.joblib`) using the original Lab 4 pipeline (since the original estimator was evaluated in-memory and not saved to disk), and generation of canonical `metrics.json` without modifying Labs 1–7.

---

## 2. Target Platform & Environment

- **Hardware**: Apple MacBook Air M2 (8-core CPU, fanless architecture), 8 GB Unified Memory.
- **Operating System**: macOS (Darwin 24.3.0, arm64).
- **Execution Mode**: CPU-only inference and quantization. No heavy GPU/MPS computation, preventing thermal throttling and excessive memory usage.
- **Software Stack**:
  - Python: `3.11.8`
  - PyTorch: `2.3.1` (Quantized engine: `qnnpack`)
  - Torchvision: `0.18.1`
  - ONNX: `1.16.1`
  - ONNX Runtime: `1.18.0` (`CPUExecutionProvider`)

### Lab 7 Dependencies
Lab 8 reuses models, dataset utilities, and pretrained checkpoints from `lab07/` at the repository root without duplicating them:
- `lab07/src/models.py` (`BaselineCNN`, `StudentCNN`)
- `lab07/src/pruning.py` (`apply_structured_filter_pruning`)
- `lab07/src/dataset.py` (`get_fashion_mnist_dataloaders`)
- `lab07/checkpoints/baseline_teacher.pt`
- `lab07/checkpoints/student_distilled.pt`

Run all scripts from the repository root (`Machine-Learning/`) so Python resolves `lab07` and `lab08` packages cleanly. Missing Lab 7 checkpoints will raise an explicit `FileNotFoundError` indicating the expected path.

---

## 3. Directory Layout

```
lab08/
├── README.md                           # Master documentation
├── requirements.txt                    # Python dependencies
├── checkpoints/                        # Serialized model checkpoints
│   ├── baseline_dynamic_int8.pt        # Dynamic INT8 state_dict (3.76 MB)
│   ├── baseline_static_int8.pt         # Static INT8 state_dict (0.98 MB)
│   └── baseline_fp32.onnx              # Exported ONNX model (3.86 MB)
├── milestone/                          # Task 6 Individual Project Milestone
│   ├── audit_report.md                 # Lab 4 project audit report
│   ├── baseline_model.joblib           # Authentically regenerated baseline LogisticRegression
│   ├── preprocessor.joblib             # Fitted scikit-learn preprocessor
│   ├── metrics.json                    # Canonical milestone metrics JSON
│   ├── data_pipeline_manifest.json     # Pipeline integrity SHA256 manifest
│   └── export_milestone.py             # Reproducible export script
├── plots/                              # Generated high-resolution plots
│   ├── accuracy_vs_latency.png         # Test accuracy vs CPU inference latency
│   └── accuracy_vs_model_size.png      # Test accuracy vs serialized checkpoint size
├── reports/                            # In-depth technical report
│   └── report.md                       # Comprehensive analysis and deployment guide
├── results/                            # Structured CSV and JSON outputs
│   ├── dynamic_quantization_results.csv
│   ├── dynamic_quantization_results.json
│   ├── manual_quantization_fc1_results.csv
│   ├── manual_quantization_results.csv
│   ├── manual_quantization_results.json
│   ├── onnx_export_results.csv
│   ├── onnx_export_results.json
│   ├── quantization_comparison.csv     # Master 7-variant table
│   ├── quantization_comparison.json
│   ├── static_quantization_results.csv
│   └── static_quantization_results.json
├── scripts/                            # Executable CLI scripts
│   ├── run_all.py                      # Master pipeline runner
│   ├── run_task1_manual_quant.py       # Task 1 execution script
│   ├── run_task2_dynamic_quant.py      # Task 2 execution script
│   ├── run_task3_static_quant.py       # Task 3 execution script
│   ├── run_task4_onnx_export.py        # Task 4 execution script
│   └── run_task5_comparison.py         # Task 5 execution script
├── src/                                # Core library modules
│   ├── __init__.py
│   ├── benchmark.py                    # High-precision CPU benchmarking utilities
│   ├── comparison.py                   # 7-variant orchestrator & plotting
│   ├── dynamic_quant.py                # Dynamic quantization & layer inspection
│   ├── manual_quant.py                 # Manual symmetric quant algorithms
│   ├── onnx_export.py                  # ONNX export & verification
│   └── static_quant.py                 # Static PTQ & stratified calibration
└── tests/                              # Pytest test suite (19 tests)
    ├── conftest.py
    ├── test_comparison_and_milestone.py
    ├── test_dynamic_quant.py
    ├── test_manual_quant.py
    ├── test_onnx_export.py
    └── test_static_quant.py
```

---

## 4. Quickstart & Reproduction Commands

### Run Full Test Suite
```bash
.venv/bin/python -m pytest lab08/tests -v
```

### Run All Experiments End-to-End
```bash
.venv/bin/python lab08/scripts/run_all.py
```

### Run Individual Tasks
```bash
# Task 1: Manual Quantization
.venv/bin/python lab08/scripts/run_task1_manual_quant.py --layer conv1.weight

# Task 2: Dynamic Quantization
.venv/bin/python lab08/scripts/run_task2_dynamic_quant.py

# Task 3: Static Quantization
.venv/bin/python lab08/scripts/run_task3_static_quant.py --calib_samples 500

# Task 4: ONNX Export and Numerical Equivalence
.venv/bin/python lab08/scripts/run_task4_onnx_export.py --opset 14

# Task 5: 7-Variant Comparison and Plot Generation
.venv/bin/python lab08/scripts/run_task5_comparison.py

# Task 6: Milestone Export
.venv/bin/python lab08/milestone/export_milestone.py
```

---

## 5. Summary of Experimental Results

### Master 7-Variant Comparison Table

| # | Variant | Execution Engine (Host: Apple M2 CPU) | Accuracy (%) | $\Delta$ Acc (%) | Serialized Checkpoint Size (MB)* | Compression | CPU Latency (ms/batch) | CPU Throughput (samples/s) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | **Baseline (FP32)** | PyTorch Native ATen (CPU) | 90.16 | 0.00 | 3.8648 | 1.00x | 118.89 | 1,076.6 |
| 2 | **Pruned (Structured 25%)** | PyTorch Native ATen (CPU) | 86.03 | -4.13 | 2.2058 | 1.75x | 77.51 | 1,651.5 |
| 3 | **Distilled (Student FP32)** | PyTorch Native ATen (CPU) | 84.74 | -5.42 | 0.3917 | 9.87x | 16.66 | 7,683.4 |
| 4 | **Dynamic Quantization (INT8)** | PyTorch QNNPACK (CPU) | 90.15 | -0.01 | 3.7570 | 1.03x | 123.41 | 1,037.2 |
| 5 | **Static Quantization (INT8)** | PyTorch QNNPACK (CPU) | 90.09 | -0.07 | 0.9766 | 3.96x | 185.04 | 691.7 |
| 6 | **Pruned + Quantization (INT8)** | PyTorch QNNPACK (CPU) | 86.12 | -4.04 | 0.5614 | 6.88x | 108.05 | 1,184.7 |
| 7 | **Distilled + Quantization (INT8)** | PyTorch QNNPACK (CPU) | 84.68 | -5.48 | 0.1057 | 36.56x | 10.44 | 12,256.8 |

*\*Note on Terminology: "Serialized Checkpoint Size" denotes exclusively the on-disk storage space required by the serialized PyTorch state_dict file (`.pt`). This metric reflects parameter storage compression on disk, but does NOT represent the final deployed application binary size (which must incorporate framework runtime libraries, memory arenas, dynamic linkers, and application packaging).*

*\*Note on Benchmarking Backend: All variants were evaluated on the same physical Apple M2 CPU. Quantized variants (4, 5, 6, 7) executed via PyTorch's QNNPACK engine, whereas FP32 variants (1, 2, 3) executed via PyTorch's native ATen CPU backend.*

### Key Takeaways

1. **Static Quantization Compression vs. Latency**: Preserves **90.09% accuracy** (only 0.07% drop from baseline FP32) while achieving a **3.96x compression ratio** (dropping serialized checkpoint size from 3.86 MB to 0.98 MB). On the Apple M2 host CPU, static INT8 exhibits higher latency (185.04 ms vs 118.89 ms for baseline FP32). Storage compression does not automatically translate to runtime speedup under PyTorch eager mode. Hypothesized contributing factors (such as software requantization arithmetic, memory layout handling, and FP32 vector unit efficiency) remain unverified in the absence of low-level CPU profiling evidence.
2. **TinyML Theoretical Candidate**: **Distilled + Quantization** achieves a **36.56x compression ratio**, shrinking the serialized checkpoint size down to **105.7 KB** (a parameter-storage estimate that theoretically fits within a standard 256 KB microcontroller Flash budget). This figure reflects on-disk weight checkpoint size, not a verified microcontroller firmware footprint. The PyTorch `.pt` model is not ready for bare-metal TinyML deployment; full deployment would require graph conversion to TFLite Micro / CMSIS-NN C code and separate SRAM allocation for activation buffers. Throughput ($12,256\text{ samples/s}$) was benchmarked strictly on the host Apple M2 CPU, not an embedded MCU.
3. **ONNX Numerical Equivalence**: Max absolute difference between PyTorch FP32 and ONNX Runtime CPU outputs is **$7.63 \times 10^{-6}$**, comfortably below the $10^{-4}$ tolerance threshold.
4. **Dynamic Quantization Specifics**: PyTorch's native dynamic PTQ quantizes only `nn.Linear` layers (38,282 params), leaving all `Conv2d` layers (973,584 params, 96.2% of total) in FP32.
5. **Project Milestone Provenance & Integrity**: Audited Lab 4 and found that while the data pipeline and `preprocessor.joblib` were intact, `baseline_model.joblib` and `metrics.json` were not saved in Lab 4 (the baseline model was evaluated in-memory without saving the estimator). The baseline model was authentically regenerated in `lab08/milestone/` using the exact Lab 4 pipeline, target (`income`), 14 base features, stratified 70/30 split, `random_state=42`, and `LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')`, producing an exact match with Lab 4's reported metrics without mutating Labs 1–7.
