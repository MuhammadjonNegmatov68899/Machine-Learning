# Lab 8 Technical Report: Quantization, ONNX Export, and Deployment

**Course**: Machine Learning  
**Module**: Model Optimization, Quantization, and Export  
**Target Hardware**: Apple MacBook Air M2 (8-core CPU, 8 GB RAM, fanless, macOS)  
**Execution Environment**: Python 3.11.8, PyTorch 2.3.1 (`qnnpack`), ONNX 1.16.1, ONNX Runtime 1.18.0  
**Branch**: `feature/lab08-quantization-export`  

---

## 1. Executive Summary

This report presents the implementation and empirical analysis for **Lab 8: Quantization and Export**. The investigation explores numerical precision optimization (fixed-point quantization), graph conversion to open standards (ONNX), runtime verification, and cross-tier deployment optimization across edge, mobile, and microcontroller form-factors.

### Key Graded Achievements
1. **Manual Quantization**: Formulated uniform symmetric quantization and dequantization for INT8, INT4, and INT2. Demonstrated mathematically and empirically that per-channel scaling slashes Mean Squared Error (MSE) by **$2.08\times$** on convolutional weights and **$7.28\times$** on linear layers compared to per-tensor scaling.
2. **Dynamic Quantization**: Applied post-training dynamic quantization using the ARM `qnnpack` engine. Documented that PyTorch dynamically quantizes strictly `nn.Linear` layers (`fc1`, `fc2` accounting for 38,282 params / 3.78%), leaving all four `nn.Conv2d` layers (973,584 params / 96.22%) in FP32.
3. **Static Quantization**: Applied eager mode post-training static quantization (PTQ) with layer fusion (`Conv2d+ReLU`, `Linear+ReLU`) and calibrated on exactly 500 stratified training images (50/class). Converted 100% of convolutional and linear layers to INT8, achieving **$3.96\times$ compression** (0.98 MB vs. 3.86 MB) with negligible accuracy degradation (**90.09% vs. 90.16% baseline**, $\Delta = -0.07\%$).
4. **ONNX Export & Equivalence**: Exported the baseline model via `torch.onnx.export` (opset 14) and validated the execution graph via ONNX Runtime CPU. Confirmed numerical agreement within a maximum absolute difference of **$7.63 \times 10^{-6}$**, well within the required $10^{-4}$ threshold.
5. **Combined 7-Variant Tradeoff**: Built an exhaustive comparison table and generated accuracy-latency and accuracy-size trade-off plots (`accuracy_vs_latency.png` and `accuracy_vs_model_size.png`). Synthesized explicit deployment architectures for Cloud, Edge, Mobile, and TinyML tiers.
6. **Individual Project Milestone**: Audited the Lab 4 project data pipeline, verified all pipeline components, authentically regenerated the baseline Logistic Regression estimator (`baseline_model.joblib`) using the original Lab 4 pipeline (because the original estimator was evaluated in-memory and not saved to disk), and generated canonical `metrics.json` without modifying Labs 1–7.

---

## 2. Task 1: Manual Symmetric Quantization Analysis

### 2.1 Mathematical Formulation

Uniform symmetric quantization maps a continuous 32-bit floating-point weight tensor $W \in \mathbb{R}$ to a discrete signed integer grid $q \in [-q_{\max}, q_{\max}]$ with fixed zero-point $Z = 0$.

For a signed integer representation of bit-width $b \in \{8, 4, 2\}$:
$$q_{\max} = 2^{b-1} - 1, \quad q_{\min} = -q_{\max}$$
- **INT8 ($b=8$)**: $q_{\max} = 2^7 - 1 = 127, \quad q \in [-127, 127]$
- **INT4 ($b=4$)**: $q_{\max} = 2^3 - 1 = 7, \quad q \in [-7, 7]$
- **INT2 ($b=2$)**: $q_{\max} = 2^1 - 1 = 1, \quad q \in [-1, 1]$

#### Scaling Strategies
1. **Per-Tensor Scaling**:
   $$S_{\text{tensor}} = \frac{\max(|W|)}{q_{\max}}$$
   $$q = \text{clamp}\left(\left\lfloor \frac{W}{S_{\text{tensor}}} \right\rceil, -q_{\max}, q_{\max}\right)$$
   $$\hat{W} = q \times S_{\text{tensor}}$$

2. **Per-Channel Scaling**:
   For a 4D convolutional weight $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K_H \times K_W}$ or 2D linear weight $W \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$, scaling is computed independently for each output channel/slice $c \in [0, C_{\text{out}}-1]$:
   $$S_c = \frac{\max(|W_c|)}{q_{\max}}$$
   $$q_c = \text{clamp}\left(\left\lfloor \frac{W_c}{S_c} \right\rceil, -q_{\max}, q_{\max}\right)$$
   $$\hat{W}_c = q_c \times S_c$$

#### Error Metrics
- **Mean Squared Error (MSE)**:
  $$\text{MSE} = \frac{1}{N} \sum_{i=1}^N (W_i - \hat{W}_i)^2$$
- **Signal-to-Quantization-Noise Ratio (SQNR)**:
  $$\text{SQNR (dB)} = 10 \log_{10}\left( \frac{\sum W_i^2}{\sum (W_i - \hat{W}_i)^2} \right)$$

---

### 2.2 Empirical Results

We conducted full empirical evaluation on two authentic weight tensors from `lab07/checkpoints/baseline_teacher.pt`:
1. `conv1.weight`: shape $(64, 1, 3, 3)$, 576 elements, $\max(|W|) = 0.4974$, $\sigma = 0.2149$.
2. `fc1.weight`: shape $(128, 288)$, 36,864 elements, $\max(|W|) = 0.5932$, $\sigma = 0.0372$.

#### Table 1.1: Error Comparison for `conv1.weight`
| Bit Width | Scaling Method | $q_{\max}$ | Mean Scale | MSE | MAE | Max Abs Error | SQNR (dB) | Theoretical Comp. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | Per-Tensor | 127 | 0.003916 | $1.2454 \times 10^{-6}$ | 0.000971 | 0.001957 | 45.77 dB | $4\times$ |
| **8** | Per-Channel | 127 | 0.002750 | $\mathbf{5.9975 \times 10^{-7}}$ | $\mathbf{0.000632}$ | 0.001957 | $\mathbf{48.94\text{ dB}}$ | $4\times$ |
| **4** | Per-Tensor | 7 | 0.071056 | $3.9033 \times 10^{-4}$ | 0.016952 | 0.035471 | 20.81 dB | $8\times$ |
| **4** | Per-Channel | 7 | 0.049888 | $\mathbf{1.9005 \times 10^{-4}}$ | $\mathbf{0.011292}$ | 0.035471 | $\mathbf{23.94\text{ dB}}$ | $8\times$ |
| **2** | Per-Tensor | 1 | 0.497393 | $2.5087 \times 10^{-2}$ | 0.142789 | 0.320494 | 2.73 dB | $16\times$ |
| **2** | Per-Channel | 1 | 0.349218 | $\mathbf{1.0433 \times 10^{-2}}$ | $\mathbf{0.083467}$ | 0.287114 | $\mathbf{6.54\text{ dB}}$ | $16\times$ |

#### Table 1.2: Error Comparison for `fc1.weight`
| Bit Width | Scaling Method | $q_{\max}$ | Mean Scale | MSE | MAE | Max Abs Error | SQNR (dB) | Theoretical Comp. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | Per-Tensor | 127 | 0.004671 | $1.1453 \times 10^{-6}$ | 0.000746 | 0.002336 | 30.82 dB | $4\times$ |
| **8** | Per-Channel | 127 | 0.001147 | $\mathbf{1.5725 \times 10^{-7}}$ | $\mathbf{0.000239}$ | 0.002336 | $\mathbf{39.44\text{ dB}}$ | $4\times$ |
| **4** | Per-Tensor | 7 | 0.084747 | $2.5125 \times 10^{-4}$ | 0.009759 | 0.042363 | 7.41 dB | $8\times$ |
| **4** | Per-Channel | 7 | 0.020806 | $\mathbf{4.4541 \times 10^{-5}}$ | $\mathbf{0.003887}$ | 0.042363 | $\mathbf{14.92\text{ dB}}$ | $8\times$ |
| **2** | Per-Tensor | 1 | 0.593229 | $1.3382 \times 10^{-3}$ | 0.018318 | 0.301374 | 0.14 dB | $16\times$ |
| **2** | Per-Channel | 1 | 0.145645 | $\mathbf{9.0696 \times 10^{-4}}$ | $\mathbf{0.016074}$ | 0.301374 | $\mathbf{1.83\text{ dB}}$ | $16\times$ |

### 2.3 Mathematical Analysis of Scaling Dynamics

The empirical data highlights three fundamental phenomena:
1. **Exponential Error Growth Across Bit Widths**: Each halving of bit-width (from 8 to 4 to 2 bits) increases the MSE by roughly two orders of magnitude ($\sim 100\times$). INT8 exhibits an SQNR exceeding $45\text{ dB}$ (virtually indistinguishable from FP32), whereas INT2 suffers severe degradation with SQNR dropping to $<7\text{ dB}$, confirming that sub-4-bit uniform quantization without Quantization-Aware Training (QAT) destroys gradient and activation resolution.
2. **Superiority of Per-Channel Scaling**: In `conv1.weight`, per-channel scaling reduces MSE by **$51.8\%$** ($2.08\times$ reduction). In `fc1.weight`, per-channel scaling reduces MSE by **$86.3\%$** ($7.28\times$ reduction!). This divergence arises because weights in individual feature maps and fully-connected output units have heterogeneous variances. Under per-tensor scaling, a single high-magnitude channel dictates the scale $S$ for all channels, forcing channels with small dynamic ranges into very few quantization levels. Per-channel scaling adapts $S_c$ to each channel's local maximum, preserving maximal dynamic resolution.

---

## 3. Task 2: Dynamic Quantization

### 3.1 Mechanism & Implementation

Dynamic post-training quantization dynamically quantizes activations at runtime while statically quantizing weights into INT8.
- **Backend Configuration**: Activated ARM-optimized engine via `torch.backends.quantized.engine = 'qnnpack'`.
- **Target Module Set**: `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`.

### 3.2 Layer Quantization Audit: The Conv2d Limitation

A critical finding in PyTorch's native dynamic quantization API is its operational scope.
When applying `quantize_dynamic` to a Convolutional Neural Network:
- Even if `{nn.Conv2d, nn.Linear}` is supplied as `qconfig_spec`, **PyTorch leaves all `nn.Conv2d` layers untouched in FP32**.
- Why? Dynamic quantization calculates scale and zero-point parameters dynamically for input activations during each forward pass. While activation scaling is computationally efficient for matrix multiplications (`nn.Linear`, `nn.LSTM`), calculating dynamic scales across large 4D spatial feature maps during `Conv2d` forward passes incurs prohibitive memory-bandwidth overhead without an offline calibration step.

#### Table 2.1: Layer-by-Layer Architectural Audit
| Module Name | Original Class | Converted Class | Quantized? | Parameters | Parameter Share |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `conv1` | `nn.Conv2d` | `nn.Conv2d` | ❌ No (FP32) | 640 | 0.06% |
| `conv2` | `nn.Conv2d` | `nn.Conv2d` | ❌ No (FP32) | 73,856 | 7.30% |
| `conv3` | `nn.Conv2d` | `nn.Conv2d` | ❌ No (FP32) | 276,720 | 27.35% |
| `conv4` | `nn.Conv2d` | `nn.Conv2d` | ❌ No (FP32) | 622,368 | 61.51% |
| `fc1` | `nn.Linear` | `LinearPackedParams` | ✅ **Yes (INT8)** | 36,992 | 3.66% |
| `fc2` | `nn.Linear` | `LinearPackedParams` | ✅ **Yes (INT8)** | 1,290 | 0.13% |
| **Total** | — | — | **3.78% Quantized** | **1,011,866** | **100.0%** |

### 3.3 Dynamic Quantization Performance
- **Test Accuracy**: **$90.15\%$** (vs. $90.16\%$ FP32 baseline, $\Delta = -0.01\%$).
- **Serialized Model Size**: **$3.7570\text{ MB}$** (vs. $3.8648\text{ MB}$ FP32, $1.03\times$ compression). Because 96.22% of parameters reside in the four conv layers, quantizing only FC layers yields modest storage savings.
- **CPU Latency**: **$123.41\text{ ms}$** per batch of 128 ($0.964\text{ ms}$/sample), comparable to FP32 ($118.89\text{ ms}$).

---

## 4. Task 3: Static Quantization & Calibration

### 4.1 Calibration Procedure & Layer Fusion

Static Post-Training Quantization (PTQ) quantizes both weights and activations offline into INT8, avoiding runtime scale calculation.

1. **Quantizable Architecture**:
   Wrapped `BaselineCNN` inside `QuantizableBaselineCNN` with `torch.ao.quantization.QuantStub()` at the input and `DeQuantStub()` at the output.
2. **Layer Fusion**:
   Fused consecutive operator pairs into atomic quantized kernels:
   - `conv1 + relu1` $\rightarrow$ `ConvReLU2d`
   - `conv2 + relu2` $\rightarrow$ `ConvReLU2d`
   - `conv3 + relu3` $\rightarrow$ `ConvReLU2d`
   - `conv4 + relu4` $\rightarrow$ `ConvReLU2d`
   - `fc1 + relu_fc` $\rightarrow$ `LinearReLU`
   - `fc2` $\rightarrow$ `Linear`
   Module fusion combines adjacent operators into single computational kernels, eliminating intermediate memory roundtrips and tensor allocations between operations.
3. **Stratified Calibration**:
   Extracted exactly **500 representative training images** using balanced stratified sampling (exactly 50 samples per class for Fashion-MNIST classes 0–9, seed 42).
4. **Observer Profiling**:
   Executed forward pass through the prepared model with `HistogramObserver` collecting activation distribution histograms.
5. **Integer Conversion**:
   Converted observers to static scale/zero-point parameters using `torch.ao.quantization.convert`.

### 4.2 Why the Calibration Subset Must Represent the Real Distribution

In static quantization, intermediate activations are mapped to 8-bit integers via an affine transformation:
$$q = \text{clamp}\left(\left\lfloor \frac{x}{S} \right\rceil + Z, 0, 255\right)$$
where the scale factor $S = \frac{x_{\max} - x_{\min}}{255}$ and zero-point $Z$ are precomputed strictly from the calibration dataset.

If the calibration subset fails to represent the true input distribution $P(X)$:
1. **Clipping / Saturation Distortion**: If the calibration set contains only low-contrast or subdued samples, the observed dynamic range $[x_{\min}, x_{\max}]$ will underestimate the actual operational activation magnitudes. In production, unrepresented inputs will exceed $x_{\max}$ and be clamped to 255, introducing severe nonlinear saturation distortion that degrades classification boundaries.
2. **Underflow / Quantization Step Inflation**: If the calibration set contains anomalous outlier spikes not representative of typical inputs, the observed range $[x_{\min}, x_{\max}]$ will be artificially inflated. This results in an excessively large scale factor $S$, clustering all normal activations into a tiny subset of integer bins and destroying feature discriminability.
3. **Error Accumulation across Deep Networks**: Because deep CNNs chain layers sequentially, a scale distortion in `conv1` feeds distorted inputs into `conv2`, cascading quantization noise exponentially throughout the network.

Stratified sampling guarantees that all classes $Y \in \{0, \dots, 9\}$ contribute equally to the calibration distribution, ensuring optimal histogram binning across all latent feature channels.

### 4.3 Static Quantization Performance
- **Test Accuracy**: **$90.09\%$** (retains $99.92\%$ of FP32 baseline performance).
- **Serialized Model Size**: **$0.9766\text{ MB}$** (dropped from $3.8648\text{ MB}$, a **$3.96\times$ compression ratio**).
- **CPU Inference Latency**: **$185.04\text{ ms}$** per batch ($1.446\text{ ms}$/sample).
- **Layer Coverage**: **$100.0\%$** of Conv2d and Linear parameters converted to INT8.

---

## 5. Task 4: ONNX Export and Equivalence Verification

### 5.1 Export Protocol

The baseline model was exported using `torch.onnx.export` with the following configuration:
- **Format**: ONNX protobuf (`baseline_fp32.onnx`, opset 14).
- **Dynamic Axes**: `{"input": {0: "batch_size"}, "output": {0: "batch_size"}}` enabling variable batch inference.
- **Graph Validation**: Validated structural consistency using `onnx.checker.check_model()`.

### 5.2 Numerical Equivalence Testing

We tested numerical agreement on authentic Fashion-MNIST test samples by passing identical inputs through PyTorch CPU and ONNX Runtime CPU (`CPUExecutionProvider`):

$$\Delta_{\max} = \max_{b, c} |y_{\text{pytorch}}(b, c) - y_{\text{onnx}}(b, c)|$$

#### Table 4.1: Numerical Equivalence Metrics
| Metric | Measured Value | Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Max Absolute Difference** | **$7.6294 \times 10^{-6}$** | $< 1.0 \times 10^{-4}$ | **Passed** |
| **Mean Absolute Difference** | **$1.5238 \times 10^{-6}$** | — | **Passed** |
| **NumPy `allclose` (atol=1e-4)** | `True` | `True` | **Passed** |
| **Test Accuracy Match** | 90.16% vs 90.16% | Exact | **Identical** |

The maximum absolute difference of $7.63 \times 10^{-6}$ is well within the $10^{-4}$ requirement and is attributable entirely to minor floating-point associativity differences in matrix multiplication kernels between PyTorch's ATen backend and ONNX Runtime's MLAS GEMM backend.

### 5.3 Framework & Runtime Comparison
- **PyTorch FP32 CPU**: Latency = $118.81\text{ ms}$, Size = $3.8648\text{ MB}$, Accuracy = $90.16\%$.
- **ONNX Runtime FP32 CPU**: Latency = $356.43\text{ ms}$, Size = $3.8622\text{ MB}$, Accuracy = $90.16\%$.
- **Quantized ONNX Finding**: Attempting dynamic INT8 quantization via `onnxruntime.quantization.quantize_dynamic` on macOS ARM revealed that ONNX Runtime's default CPU execution provider does not provide an active kernel for `ConvInteger(10)` nodes on ARM architectures without custom build flags. This highlights the practical advantage of PyTorch's native `qnnpack` engine on Apple Silicon.

---

## 6. Task 5: Combined 7-Variant Comparison & Deployment

### 6.1 Complete Experimental Comparison Table

All seven models were evaluated on the complete Fashion-MNIST test dataset (10,000 samples) under identical CPU batching conditions (batch size 128, 30 benchmark runs after 10 warmup iterations).

#### Table 5.1: Master 7-Variant Benchmark Results
| # | Variant | Execution Engine (Host: Apple M2 CPU) | Test Accuracy (%) | Accuracy Delta ($\Delta\%$) | Serialized Checkpoint Size (MB)* | Compression Ratio | Mean Batch Latency (ms) | Mean Sample Latency (ms) | Throughput (samples/s) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | **Baseline (FP32)** | PyTorch Native ATen (CPU) | **90.16%** | 0.00% | 3.8648 MB | 1.00x | 118.89 ms | 0.929 ms | 1,076.6 |
| 2 | **Pruned (Structured 25% FP32)** | PyTorch Native ATen (CPU) | 86.03% | -4.13% | 2.2058 MB | 1.75x | 77.51 ms | 0.606 ms | 1,651.5 |
| 3 | **Distilled (Student FP32)** | PyTorch Native ATen (CPU) | 84.74% | -5.42% | 0.3917 MB | 9.87x | 16.66 ms | 0.130 ms | 7,683.4 |
| 4 | **Dynamic Quantization (INT8)** | PyTorch QNNPACK (CPU) | 90.15% | -0.01% | 3.7570 MB | 1.03x | 123.41 ms | 0.964 ms | 1,037.2 |
| 5 | **Static Quantization (INT8)** | PyTorch QNNPACK (CPU) | **90.09%** | **-0.07%** | **0.9766 MB** | **3.96x** | **185.04 ms** | 1.446 ms | 691.7 |
| 6 | **Pruned + Quantization (INT8)** | PyTorch QNNPACK (CPU) | 86.12% | -4.04% | 0.5614 MB | 6.88x | 108.05 ms | 0.844 ms | 1,184.7 |
| 7 | **Distilled + Quantization (INT8)** | PyTorch QNNPACK (CPU) | 84.68% | -5.48% | **0.1057 MB** | **36.56x** | **10.44 ms** | **0.082 ms** | **12,256.8** |

*\*Note on Terminology: "Serialized Checkpoint Size" denotes exclusively the on-disk storage space required by the serialized PyTorch state_dict file (`.pt`). This metric reflects model parameter storage on disk, but does NOT represent the final deployed application binary size (which must incorporate framework runtime libraries, memory arenas, dynamic linkers, and platform OS packaging).*

*\*Note on Benchmarking Backend: All seven variants were benchmarked on the identical physical Apple M2 CPU hardware (macOS, batch size 128, 10 warmup runs, 30 timed iterations). Quantized variants (4, 5, 6, 7) executed via PyTorch's QNNPACK engine, whereas FP32 variants (1, 2, 3) executed via PyTorch's native ATen CPU backend.*

---

### 6.2 Analysis of Static INT8 Latency on Apple Silicon: Compression vs. Acceleration

An essential academic finding from Table 5.1 is that **Static Quantization (INT8) exhibits higher CPU inference latency than Baseline (FP32)** ($185.04\text{ ms}$ vs. $118.89\text{ ms}$ per batch of 128 on the Apple M2 host CPU).

To maintain scientific rigor, we explicitly distinguish **experimentally verified facts** from **unverified architectural hypotheses**:

#### Part A: Experimentally Verified Facts
1. **Measured Latency Disparity**: Under identical benchmark conditions on the same physical Apple M2 CPU (batch size 128, 10 warmup runs, 30 timed iterations), PyTorch's eager-mode static quantization executed via the QNNPACK engine is slower ($185.04\text{ ms}$) than native FP32 execution via PyTorch's default ATen CPU backend ($118.89\text{ ms}$).
2. **Decoupling of Storage Compression from Execution Latency**: Serialized checkpoint size decreased by **$3.96\times$** (from $3.8648\text{ MB}$ to $0.9766\text{ MB}$), demonstrating that in this software environment, on-disk parameter compression does not translate to execution acceleration.
3. **Dynamic Quantization Contrast**: Dynamic quantization (which converts strictly `nn.Linear` layers) exhibited latency virtually identical to baseline ($123.41\text{ ms}$ vs. $118.89\text{ ms}$), showing that the measured latency regression is localized to the statically quantized convolutional graph.
4. **Execution Engine Differentiation**: All models executed on the identical physical Apple M2 CPU hardware; however, QNNPACK is the quantization runtime engine that executes quantized integer operations, whereas FP32 variants execute via PyTorch's default native ATen CPU backend.

#### Part B: Potential Contributing Factors & Hypotheses (Unverified Without Profiling Traces)
*Important Academic Distinction: Because no low-level hardware performance-counter profiling (such as Apple Instruments, PMU counter traces, or instruction-level profiling) was conducted in this lab, the following points are strictly working hypotheses derived from runtime architecture literature. They are NOT proven causes:*
- *Hypothesis 1 (Floating-Point Vectorization Throughput)*: It is hypothesized that PyTorch's native ATen FP32 kernels achieve high instruction-level parallelism on Apple Silicon vector hardware, whereas QNNPACK's INT8 kernels in PyTorch 2.3.1 eager mode may not achieve equivalent efficiency for this specific convolutional network geometry (channel dimensions $1\text{–}288$, kernel size $3\times 3$). *Status: Unverified hypothesis without PMU instruction-retired metrics.*
- *Hypothesis 2 (Software Requantization Arithmetic & Layout Transformations)*: It is hypothesized that in eager mode, QNNPACK performs per-operator requantization arithmetic and memory layout transpositions between operator boundaries in software rather than executing as a fused kernel graph. *Status: Unverified hypothesis without execution-trace profiling.*
- *Hypothesis 3 (Absence of Memory-Bandwidth Bottleneck)*: On systems where inference is heavily memory-bandwidth bound (e.g. LLMs reading gigabytes of weights across narrow buses), 8-bit quantization accelerates execution by reducing bytes transferred from DRAM. On the Apple M2, whose unified memory architecture delivers over $100\text{ GB/s}$ of bandwidth, a $3.86\text{ MB}$ FP32 CNN does not saturate memory bandwidth. Consequently, reducing parameter transfer cannot yield significant latency reduction. *Status: Unverified hypothesis without memory-bus profiling.*

*Conclusion*: We report the measured latency values as verified empirical facts, while explicitly acknowledging that microarchitectural explanations (e.g. NEON, Accelerate.framework, layout conversions, or requantization overhead) remain hypotheses in the absence of low-level profiling.

---

### 6.3 Tradeoff Visualizations

Two high-resolution diagnostic plots were generated in `lab08/plots/`:
1. `lab08/plots/accuracy_vs_latency.png`: Visualizes the trade-off between test accuracy and CPU inference latency.
2. `lab08/plots/accuracy_vs_model_size.png`: Illustrates the compression efficiency across bit-widths and architectures.

![Accuracy vs Latency](../plots/accuracy_vs_latency.png)

![Accuracy vs Serialized Checkpoint Size](../plots/accuracy_vs_model_size.png)

---

### 6.4 Deployment Tier Selection & Platform Constraints

Based strictly on empirical measurements, we establish the following deployment recommendations:

#### 1. Cloud Deployment
- **Recommended Variant**: **Variant 1 (Baseline FP32)** or **Variant 5 (Static Quantization INT8)**.
- **Justification**: Cloud environments (AWS, GCP, Azure) are provisioned with ample RAM, high-bandwidth accelerators, and abundant thermal headroom. Baseline FP32 provides the peak accuracy of $90.16\%$. If serving cost and memory footprint are prioritized on high-density CPU instances, Static Quantization delivers virtually identical accuracy ($90.09\%$) with a $3.96\times$ reduction in host memory usage.

#### 2. Edge Deployment (Gateway / Industrial PC)
- **Recommended Variant**: **Variant 5 (Static Quantization INT8)** or **Variant 6 (Pruned + Quantization INT8)**.
- **Justification**: Edge devices (such as single-board computers, embedded gateways, and industrial IPCs) operate under constrained memory bandwidth and strict thermal envelopes ($5\text{–}15\text{ W}$). Static Quantization reduces serialized model parameters to $0.98\text{ MB}$ (a $3.96\times$ reduction compared to baseline FP32), significantly lowering non-volatile storage consumption, network transfer overhead for remote updates, and memory bus bandwidth during parameter loading. If higher throughput is prioritized over absolute top-1 accuracy, Pruned + Quantization provides $1,185\text{ samples/s}$ on CPU with a $0.56\text{ MB}$ parameter footprint.
- **Academic Caveat**: We do not claim that this model resides entirely within processor caches or eliminates DRAM memory bottlenecks. Active inference memory comprises not only static model weights but also intermediate activation feature maps (which scale with batch size) and framework runtime buffers. Specific cache residency can only be established for designated hardware platforms with documented cache topologies and hardware performance-counter profiling.

#### 3. Mobile Deployment (iOS / Android Smartphones)
- **Recommended Variant**: **Variant 3 (Distilled Student FP32)** or **Variant 5 (Static Quantization INT8)**.
- **Justification**: Mobile operating systems enforce strict application package size budgets, background memory limits, and stringent battery drain restrictions. Distilled Student FP32 provides rapid CPU execution ($16.66\text{ ms}$/batch on the host M2 CPU, $7,683\text{ samples/s}$) with a compact $0.39\text{ MB}$ parameter footprint. For applications where classification accuracy is critical, Static Quantization ($0.98\text{ MB}$) provides $90.09\%$ accuracy while remaining well under typical mobile application download and memory constraints ($<10\text{ MB}$).

#### 4. TinyML Deployment (Microcontrollers / Embedded Sensor Nodes)
- **Potential Architectural Candidate (Theoretical Only)**: **Variant 7 (Distilled + Quantization INT8)** (Theoretical architecture candidate only; not verified on bare-metal hardware).
- **Hardware Context**: Bare-metal microcontrollers (e.g., ARM Cortex-M4/M7, ESP32) impose severe physical hardware boundaries:
  - Non-volatile Flash storage: typically $256\text{ KB}\text{ – }1\text{ MB}$.
  - Volatile SRAM budget: typically $64\text{ KB}\text{ – }512\text{ KB}$.
  - Compute engines: Low-power cores operating at $80\text{–}480\text{ MHz}$, often lacking hardware floating-point units (FPUs) or double-precision acceleration.
- **Evaluation of Investigated Variants Against Constraints**:
  - **Baseline FP32 ($3.86\text{ MB}$)**: **UNSUPPORTED**. Exceeds the total Flash storage capacity of typical microcontrollers by over $400\%$ and cannot be accommodated in SRAM.
  - **Dynamic Quantization ($3.76\text{ MB}$)**: **UNSUPPORTED**. Weights remain predominantly FP32, exceeding memory budgets, and the dynamic activation profiling requires full runtime framework support.
  - **Structured Pruned FP32 ($2.21\text{ MB}$)**: **UNSUPPORTED**. Far exceeds target microcontroller Flash storage.
  - **Distilled + Quantization ($0.1057\text{ MB} \approx 105.7\text{ KB}$ serialized checkpoint size)**: The only investigated architecture whose raw parameter-storage estimate falls within the storage limits of a standard $256\text{ KB}$ microcontroller Flash budget. Note that $105.7\text{ KB}$ denotes strictly the serialized weight checkpoint size on disk, NOT a verified microcontroller firmware binary footprint or compiled executable size.
- **Crucial Academic Distinctions & Limitations**:
  1. **Model is NOT Ready for Bare-Metal Deployment**: The model artifact is a serialized PyTorch `.pt` state dict, which requires the full PyTorch/Python or LibTorch runtime and is **not deployable directly on bare-metal microcontrollers** (e.g., STM32, ESP32). Preparing this model for bare-metal execution would require an extensive conversion pipeline: exporting to ONNX or TensorFlow Lite, quantizing activations to integer formats supported by embedded runtimes, mapping operators to micro-kernels (e.g. ARM CMSIS-NN or TFLite Micro), allocating static tensor arena buffers, and compiling as embedded C/C++ firmware. This engineering process was not performed.
  2. **Required Lowering Pipeline**: Production TinyML deployment would require exporting the model graph into an embedded flatbuffer `.tflite` model, followed by compilation using a bare-metal runtime such as TensorFlow Lite for Microcontrollers (TFLite Micro) or ARM CMSIS-NN C code.
  3. **Flash vs. SRAM Memory Separation**: The $105.7\text{ KB}$ figure denotes strictly the serialized checkpoint parameter-storage estimate, not a verified microcontroller firmware footprint. Microcontroller deployment separately requires sufficient volatile SRAM to host the activation tensor arena (buffers holding intermediate feature maps for the largest layer) alongside framework runtime state.
  4. **Host M2 vs. Microcontroller Throughput**: The measured throughput of **$12,256\text{ samples/s}$ ($10.44\text{ ms}$ per batch of 128)** was measured exclusively on the **Apple M2 host CPU (8 cores @ 3.5 GHz)**. On an actual 160 MHz microcontroller running single-sample inference (batch size 1), throughput would be vastly lower (typically $5\text{–}50\text{ inferences/s}$). We present the M2 measurement strictly as host CPU benchmark data, not as embedded microcontroller performance.

---

## 7. Task 6: Individual Project Milestone Audit

### 7.1 Lab 4 Asset Audit

In accordance with milestone instructions and the non-modification constraint on Labs 1–7:
1. **Data Pipeline**:
   - `lab04/src/dataset.py`: Verified intact.
   - `lab04/src/validation.py`: Verified intact.
   - `lab04/src/preprocessing.py`: Verified intact.
   - `lab04/src/feature_engineering.py`: Verified intact.
   - `lab04/run_pipeline.py`: Verified intact.
2. **Trained Baseline Model**:
   - Lab 4 fitted the baseline `LogisticRegression` model during pipeline execution, but only serialized `preprocessor.joblib`. The estimator `baseline_model.joblib` was not persisted to disk in `lab04/results/`.
3. **`metrics.json`**:
   - Lab 4 recorded performance metrics in `model_comparison.csv` and `model_comparison.md`, alongside `validation_report.json`. A file named `metrics.json` was absent in `lab04/results/`.

### 7.2 Milestone Artifact Generation & Provenance Documentation

To satisfy milestone requirements without modifying `lab04/`, `lab08/milestone/export_milestone.py` was executed:
- **Reconstructed Baseline Model (Not Original Saved File)**: In Lab 4, only `preprocessor.joblib` was saved to disk; `model_base` was evaluated in-memory without serializing `baseline_model.joblib`. Therefore, `lab08/milestone/baseline_model.joblib` is an **authentically reconstructed estimator**, produced by executing the original Lab 4 pipeline.
- **Verification of Exact Equivalence**:
  - Raw Data: Ingested `lab04/data/raw/adult_raw.parquet` (UCI Adult dataset, 48,842 rows).
  - Target: Binary `income` column mapped to 0 (<=50K) and 1 (>50K).
  - Feature Subset: Exactly 14 base features (6 numerical: `age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week`; 8 categorical: `workclass, education, marital-status, occupation, relationship, race, sex, native-country`).
  - Preprocessing: Exact 70/30 stratified train/test split with `random_state=42`, training-only deduplication, `StandardScaler` for numerical features and `OneHotEncoder(handle_unknown='ignore')` for categorical features strictly fitted on the training split.
  - Model Configuration: `LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')`.
- **Exported Milestone Artifacts**:
  - Exported [`baseline_model.joblib`](../milestone/baseline_model.joblib).
  - Exported [`preprocessor.joblib`](../milestone/preprocessor.joblib).
  - Exported [`metrics.json`](../milestone/metrics.json).

#### Table 7.1: Verification Against Lab 4 Results
| Metric | Authentic Lab 4 CSV (`model_comparison.csv`) | Milestone JSON (`metrics.json`) | Status |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.8540 | 0.8540 | Exact Match |
| **F1-Score** | 0.6601 | 0.6601 | Exact Match |
| **Precision** | 0.7448 | 0.7448 | Exact Match |
| **Recall** | 0.5927 | 0.5927 | Exact Match |
| **ROC-AUC** | 0.9058 | 0.9058 | Exact Match |

---

## 8. Remaining Academic & Engineering Limitations

1. **Hardware-Specific Microkernel Dispatch (Compression vs. Acceleration)**:
   Post-training static quantization achieved a $3.96\times$ serialized checkpoint size reduction ($0.98\text{ MB}$ vs. $3.86\text{ MB}$) and retained $90.09\%$ accuracy. However, on the Apple M2 CPU, inference latency in PyTorch eager mode was higher for INT8 ($185.04\text{ ms}$) than native FP32 ($118.89\text{ ms}$). While several architectural hypotheses exist—such as software requantization arithmetic, layout transformations, or differences between native ATen FP32 routines and QNNPACK INT8 kernels—these remain unverified hypotheses without low-level CPU profiling evidence. What is empirically verified is that parameter storage compression ($3.96\times$) does not automatically translate to runtime acceleration under PyTorch eager mode on this processor. Achieving lower latency on Apple hardware would require ahead-of-time (AOT) graph compilation or lowering to Apple Neural Engine (ANE) via CoreML.
2. **TinyML Bare-Metal Execution Boundary**:
   The distilled INT8 student model possesses a serialized checkpoint size of $105.7\text{ KB}$ ($0.1057\text{ MB}$ parameter-storage estimate), making it the only investigated architecture whose raw parameter storage theoretically fits within the $256\text{ KB}$ Flash capacity of low-cost microcontrollers. However, this figure is strictly a serialized checkpoint size on disk, not a verified MCU firmware binary footprint. The model is NOT ready for bare-metal TinyML deployment: it was neither exported to an embedded flatbuffer format (such as TFLite Micro) nor compiled with micro-kernels (such as ARM CMSIS-NN). Furthermore, volatile SRAM requirements for activation tensor arenas and framework overhead were not characterized on embedded hardware. The measured throughput of $12,256\text{ samples/s}$ reflects host Apple M2 CPU execution, not embedded microcontroller performance.
3. **ONNX Runtime ARM Quantized Kernel Availability**:
   While FP32 ONNX export achieved numerical equivalence within $7.63 \times 10^{-6} < 10^{-4}$, dynamic INT8 quantization within ONNX Runtime failed because `CPUExecutionProvider` on macOS ARM lacks a native implementation for `ConvInteger(10)` nodes. Production INT8 ONNX deployment on ARM requires static QDQ quantization with specific EP backends.
4. **Dataset Complexity Scope**:
   All CNN quantization experiments were conducted on Fashion-MNIST (single-channel $28 \times 28$). While optimal for reproducible, energy-efficient CPU benchmarking on fanless hardware without thermal throttling, higher-resolution multi-channel datasets (such as ImageNet or CIFAR-100) often exhibit wider activation dynamic ranges and may require Quantization-Aware Training (QAT) to preserve accuracy at 4-bit or 2-bit precisions.

---

## 9. Summary & Verification Checklist

- [x] **Repository integrity**: Labs 1–7 remain 100% untouched (`git status` confirms zero modifications outside `lab08/`).
- [x] **Branch**: `feature/lab08-quantization-export` checked out and updated.
- [x] **Task 1 Manual Quantization**: Mathematical implementation of INT8, INT4, INT2 with per-tensor and per-channel scaling. Real calculated values recorded in CSV and JSON.
- [x] **Task 2 Dynamic Quantization**: Evaluated on `qnnpack` backend. Layer inspection documented.
- [x] **Task 3 Static Quantization**: Layer fusion, calibration on exactly 500 stratified training images, and theoretical documentation completed.
- [x] **Task 4 ONNX Export**: Valid opset 14, numerical equivalence within $7.63 \times 10^{-6} < 10^{-4}$ verified against ONNX Runtime.
- [x] **Task 5 Combined Comparison**: All 7 variants benchmarked on CPU, CSV table produced, 2 plots generated, deployment tiers analyzed.
- [x] **Task 6 Individual Project Milestone**: Lab 4 audited, milestone baseline model and `metrics.json` committed to `lab08/milestone/`.
- [x] **Test Suite**: 19 unit tests implemented and passing.
