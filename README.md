# Machine Learning Coursework

This repository brings together the complete laboratory assignments and coursework for the **Machine Learning** university course. Each laboratory is maintained as an isolated, self-contained project with its own source code, dependencies, empirical measurements, result tables, plots, and technical report.

---

## Repository Structure

```text
Machine-Learning/
├── README.md                      # Repository overview and lab navigation
├── requirements.txt               # Shared reference dependencies
├── .gitignore                     # Repository-wide ignore rules (.venv, data, caches)
│
├── lab01/                         # Lab 1: Profiling and Multi-Device Deployment
├── lab02/                         # Lab 2: Multi-Layer Neural Network from Scratch
├── lab03/                         # Lab 3: Architectures and Their Costs
├── lab04/                         # Lab 4: Data Engineering, Validation, and Model Auditing
├── lab05/                         # Lab 5: Frameworks and Automatic Differentiation
├── lab06/                         # Lab 6: Training Pipelines, Profiling, and Project Proposal
├── lab07/                         # Lab 7: Compression — Pruning and Distillation
├── lab08/                         # Lab 8: Quantization and Export
└── lab09/                         # Lab 9: Benchmarking and Acceleration Concepts
```

Every laboratory follows the same internal convention:

```text
labNN/
├── README.md            # Setup and execution guide
├── report.md            # (or reports/report.md) technical report and findings
├── requirements.txt     # Pinned dependencies for this lab
├── src/                 # Implementation modules
├── scripts/             # Task entry points and the main runner
├── results/             # Raw CSV/JSON measurements and summary tables
├── plots/               # Generated figures
└── tests/               # Automated pytest suite
```

---

## Laboratories Overview

### [Lab 1: Multi-Device Deployment & Profiling](lab01/)
- **Focus**: Edge and TinyML constraints, model profiling, and hardware resource budgeting.
- **Key Deliverables**: Logistic Regression and Random Forest models on tabular data, memory footprint and inference latency profiling, and micro-controller deployment feasibility analysis.
- **Documentation**: [Lab 1 Technical Report](lab01/report.md)

### [Lab 2: Multi-Layer Neural Network from Scratch](lab02/)
- **Focus**: First-principles implementation of a Multi-Layer Perceptron (MLP) using only pure NumPy.
- **Key Deliverables**: Manual forward propagation, analytical backpropagation via the chain rule, two-sided numerical gradient checking, mini-batch gradient descent, and hyperparameter sensitivity sweeps across hidden layer dimensions and learning rates.
- **Documentation**: [Lab 2 README](lab02/README.md) • [Lab 2 Technical Report](lab02/report.md)

### [Lab 3: Architectures and Their Costs](lab03/)
- **Focus**: Comparative study of three fundamental neural network paradigms—**MLP**, **CNN**, and **Vision Transformer (Attention)**—on Fashion-MNIST.
- **Key Deliverables**: Parameter derivations and automated counting; theoretical FLOPs vs. MACs ($1\text{ MAC} = 2\text{ FLOPs}$) contrasted against `thop.profile`; repeatable latency benchmarks across batch sizes on Apple Silicon MPS and CPU; training dynamics with Adam; and architectural/system-level trade-off analysis.
- **Documentation**: [Lab 3 README](lab03/README.md) • [Lab 3 Technical Report](lab03/report.md)

### [Lab 4: Data Engineering, Validation, and Model Auditing](lab04/)
- **Focus**: Leakage-free data engineering, validation, feature engineering, and model auditing on the **UCI Adult (Census Income)** dataset.
- **Key Deliverables**: Raw ingestion from OpenML with schema/missingness/range audits, reproducible 70/30 stratified split, safe derived features (`capital_net`, `hours_per_age`), Logistic Regression baseline comparison, a formal data card, and a reproducible conflicting-label audit.
- **Documentation**: [Lab 4 README](lab04/README.md) • [Lab 4 Technical Report](lab04/report.md) • [Data Card](lab04/data_card.md)

### [Lab 5: Frameworks and Automatic Differentiation](lab05/)
- **Focus**: The mechanics and performance of automatic differentiation and deep learning frameworks.
- **Key Deliverables**: A scalar reverse-mode AD engine (`Value` node, dynamic DAG, reverse topological accumulation) verified against PyTorch autograd and central finite differences ($\max|\nabla - \nabla_{\text{ref}}| < 10^{-6}$); end-to-end training of a $2\rightarrow8\rightarrow1$ MLP on `make_moons` with the custom engine vs. PyTorch; and benchmarks of Eager / Traced / Scripted / Compiled execution plus tensor stride and contiguity effects.
- **Documentation**: [Lab 5 README](lab05/README.md) • [Lab 5 Technical Report](lab05/report.md)

### [Lab 6: Training Pipelines, Hardware Profiling, and Project Proposal](lab06/)
- **Focus**: A reproducible, production-grade training pipeline built around the best CNN from Lab 3 on Fashion-MNIST.
- **Key Deliverables**: Eight tasks spanning a YAML-driven pipeline with deterministic seeding, checkpointing and MLflow tracking; PyTorch macro-phase and operator-level profiling; a DataLoader worker concurrency sweep; batch-size/hardware trade-off study; optimizer and LR-scheduler comparison; gradient accumulation; stateful checkpoint interruption/resumption; and an individual edge-deployment project proposal.
- **Documentation**: [Lab 6 README](lab06/README.md) • [Lab 6 Technical Report](lab06/report.md)

### [Lab 7: Compression — Pruning and Distillation](lab07/)
- **Focus**: Model compression following Reddi et al., Chapter 9 (*Efficient AI*) and Chapter 10 (*Model Optimizations*).
- **Key Deliverables**: Training of an oversized baseline CNN (~1M parameters) and a compact student (~100k); magnitude, layer-wise and structured filter pruning with fixed-mask fine-tuning; Hinton knowledge distillation; CPU/MPS latency and dense-vs-sparse storage analysis; and a synthesis of the Four Pillars of efficiency (Data, Model, Compute, Energy).
- **Documentation**: [Lab 7 README](lab07/README.md)

### [Lab 8: Quantization and Export](lab08/)
- **Focus**: Post-training quantization, fixed-point analysis, and graph export on Apple Silicon (CPU-only).
- **Key Deliverables**: Manual symmetric INT8/INT4/INT2 quantization with per-tensor and per-channel scaling; dynamic and static post-training quantization (`qnnpack`, layer fusion, 500-image calibration); ONNX export (opset 14) with $10^{-4}$ numerical equivalence checks; a seven-variant comparison across deployment tiers (Cloud, Edge, Mobile, TinyML); and a project milestone that regenerates the Lab 4 baseline model and `metrics.json` without touching Labs 1–7.
- **Documentation**: [Lab 8 README](lab08/README.md)

### [Lab 9: Benchmarking and Acceleration Concepts](lab09/)
- **Focus**: Rigorous benchmarking methodology and runtime acceleration on Apple Silicon (MacBook Air M2, 8 GB, CPU-only).
- **Key Deliverables**: A written benchmark protocol; single-sample latency distributions; throughput scaling across batch sizes; CPU thread scaling; a roofline-style experiment against published M2 peak specifications; energy and carbon estimation with `codecarbon`; and a PyTorch vs. ONNX Runtime comparison. Reuses the Lab 7 baseline checkpoint, the Lab 8 ONNX export, and the Lab 3 Fashion-MNIST data.
- **Documentation**: [Lab 9 README](lab09/README.md) • [Lab 9 Report](lab09/reports/report.md) • [Benchmark Protocol](lab09/reports/benchmark_protocol.md)

---

## Environment & Setup

Each laboratory contains its own pinned `requirements.txt`. To set up a global environment:

```bash
# Clone the repository
git clone https://github.com/MuhammadjonNegmatov68899/Machine-Learning.git
cd Machine-Learning

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (e.g., for Lab 9)
pip install -r lab09/requirements.txt
```

Labs 3 and later target Python 3.11, PyTorch 2.3.1 and the Apple Silicon (arm64) stack; Labs 7–9 share the baseline CNN checkpoint and ONNX artifacts produced along the way. Datasets are downloaded at runtime and are excluded from version control by `.gitignore`.
