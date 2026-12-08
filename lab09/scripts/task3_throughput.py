"""Task 3: Throughput scaling across batch sizes [1, 2, 4, 8, 16, 32, 64, 128]."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.src.plotting import plot_throughput_scaling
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

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]


def run_task3(
    batch_sizes: List[int] = BATCH_SIZES,
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
) -> list:
    ensure_dirs()
    set_seed(seed)
    model = load_baseline_cnn()
    rows = []

    for b in batch_sizes:
        x = load_fashion_mnist_sample(batch_size=b, seed=seed)

        def _infer() -> None:
            with torch.inference_mode():
                _ = model(x)

        _, measured_ms = benchmark_callable(_infer, warmup=warmup, repetitions=repetitions)
        stats = summarize_latencies(measured_ms, batch_size=b)
        rows.append({"batch_size": b, **stats})

    csv_path = RESULTS_DIR / "task3_throughput_scaling.csv"
    fieldnames = ["batch_size", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "throughput_sps"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = RESULTS_DIR / "task3_throughput_scaling.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    plot_throughput_scaling(
        [r["batch_size"] for r in rows],
        [r["throughput_sps"] for r in rows],
        PLOTS_DIR / "task3_throughput_scaling.png",
    )
    return rows


if __name__ == "__main__":
    res = run_task3()
    for r in res:
        print(f"Batch {r['batch_size']:3d}: {r['throughput_sps']:.2f} samples/s (p50={r['p50_ms']:.3f} ms)")
