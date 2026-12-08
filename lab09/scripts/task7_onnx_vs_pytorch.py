"""Task 7: PyTorch vs ONNX Runtime comparison under identical protocol."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.src.plotting import plot_runtime_comparison
from lab09.src.utils import (
    DEFAULT_ONNX_PATH,
    PLOTS_DIR,
    RESULTS_DIR,
    benchmark_callable,
    ensure_dirs,
    load_baseline_cnn,
    load_fashion_mnist_sample,
    set_seed,
    summarize_latencies,
)


def run_task7(warmup: int = 10, repetitions: int = 100, seed: int = 42) -> dict:
    ensure_dirs()
    set_seed(seed)

    pt_model = load_baseline_cnn()
    x_pt = load_fashion_mnist_sample(batch_size=1, seed=seed)
    x_np = x_pt.numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = torch.get_num_threads()
    ort_sess = ort.InferenceSession(
        str(DEFAULT_ONNX_PATH),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = ort_sess.get_inputs()[0].name

    # Numerical agreement check
    with torch.inference_mode():
        pt_out = pt_model(x_pt).numpy()
    ort_out = ort_sess.run(None, {input_name: x_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    allclose = bool(np.allclose(pt_out, ort_out, rtol=1e-4, atol=1e-5))

    def _pt_infer() -> None:
        with torch.inference_mode():
            _ = pt_model(x_pt)

    def _ort_infer() -> None:
        _ = ort_sess.run(None, {input_name: x_np})

    _, pt_ms = benchmark_callable(_pt_infer, warmup=warmup, repetitions=repetitions)
    _, ort_ms = benchmark_callable(_ort_infer, warmup=warmup, repetitions=repetitions)

    pt_stats = summarize_latencies(pt_ms, batch_size=1)
    ort_stats = summarize_latencies(ort_ms, batch_size=1)

    # Compare the observed mean difference against run-to-run variation.
    # This is a descriptive effect size (Cohen's d) plus a simple magnitude check,
    # NOT a hypothesis test: the two timing samples are not independent (same process,
    # same machine, sequential runs), so a Welch's t-test would violate its assumptions.
    diff_mean_ms = pt_stats["mean_ms"] - ort_stats["mean_ms"]
    pooled_std = float(np.sqrt((pt_stats["std_ms"] ** 2 + ort_stats["std_ms"] ** 2) / 2.0))
    cohens_d = abs(diff_mean_ms) / pooled_std if pooled_std > 0 else 0.0
    exceeds_variation = bool(abs(diff_mean_ms) > pooled_std)

    summary = {
        "pytorch": pt_stats,
        "onnxruntime": ort_stats,
        "numerical_agreement": {
            "max_abs_diff": max_abs_diff,
            "allclose_rtol1e4_atol1e5": allclose,
        },
        "comparison": {
            "mean_diff_ms_pt_minus_ort": diff_mean_ms,
            "pooled_std_ms": pooled_std,
            "cohens_d": cohens_d,
            "exceeds_run_to_run_variation": exceeds_variation,
        },
        "ort_providers": ort_sess.get_providers(),
    }

    with open(RESULTS_DIR / "task7_runtime_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["runtime", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "throughput_sps"])
        for name, st in [("pytorch", pt_stats), ("onnxruntime", ort_stats)]:
            writer.writerow([
                name,
                f"{st['p50_ms']:.6f}",
                f"{st['p95_ms']:.6f}",
                f"{st['p99_ms']:.6f}",
                f"{st['mean_ms']:.6f}",
                f"{st['std_ms']:.6f}",
                f"{st['throughput_sps']:.2f}",
            ])

    with open(RESULTS_DIR / "task7_runtime_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_runtime_comparison(pt_stats, ort_stats, PLOTS_DIR / "task7_runtime_comparison.png")
    return summary


if __name__ == "__main__":
    res = run_task7()
    print(json.dumps(res, indent=2))
