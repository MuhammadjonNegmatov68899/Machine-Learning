"""Task 2: Single-sample inference latency benchmark."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.src.plotting import plot_latency_histogram
from lab09.src.utils import (
    PLOTS_DIR,
    RESULTS_DIR,
    benchmark_callable,
    ensure_dirs,
    load_baseline_cnn,
    load_fashion_mnist_sample,
    set_seed,
    summarize_latencies,
)


def run_task2(warmup: int = 10, repetitions: int = 100, seed: int = 42) -> dict:
    ensure_dirs()
    set_seed(seed)
    model = load_baseline_cnn()
    x = load_fashion_mnist_sample(batch_size=1, seed=seed)

    def _infer() -> None:
        with torch.inference_mode():
            _ = model(x)

    warmup_ms, measured_ms = benchmark_callable(_infer, warmup=warmup, repetitions=repetitions)
    stats = summarize_latencies(measured_ms, batch_size=1)
    stats["cold_start_first_ms"] = warmup_ms[0] if warmup_ms else None
    stats["warmup_mean_ms"] = sum(warmup_ms) / len(warmup_ms) if warmup_ms else None
    stats["warmup"] = warmup
    stats["repetitions"] = repetitions

    # Save raw CSV
    csv_path = RESULTS_DIR / "task2_latency_raw.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "iteration", "latency_ms"])
        for i, val in enumerate(warmup_ms, 1):
            writer.writerow(["warmup", i, f"{val:.6f}"])
        for i, val in enumerate(measured_ms, 1):
            writer.writerow(["measured", i, f"{val:.6f}"])

    # Save summary JSON
    json_path = RESULTS_DIR / "task2_latency_summary.json"
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)

    plot_latency_histogram(measured_ms, warmup_ms, stats, PLOTS_DIR / "task2_latency_histogram.png")
    return stats


if __name__ == "__main__":
    res = run_task2()
    print("Task 2 Summary:", json.dumps(res, indent=2))
