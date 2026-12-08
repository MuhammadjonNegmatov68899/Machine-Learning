"""Task 4: CPU thread scaling [1, 2, 4, 8, max]."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.src.plotting import plot_thread_scaling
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


def get_thread_counts() -> List[int]:
    max_threads = os.cpu_count() or 1
    candidates = [1, 2, 4, 8, max_threads]
    unique_sorted = sorted({t for t in candidates if 1 <= t <= max_threads})
    return unique_sorted


def run_task4(
    warmup: int = 10,
    repetitions: int = 100,
    seed: int = 42,
    save_outputs: bool = True,
) -> list:
    ensure_dirs()
    set_seed(seed)
    original_threads = torch.get_num_threads()
    model = load_baseline_cnn()
    x = load_fashion_mnist_sample(batch_size=1, seed=seed)
    thread_counts = get_thread_counts()
    rows = []

    try:
        for t in thread_counts:
            torch.set_num_threads(t)

            def _infer() -> None:
                with torch.inference_mode():
                    _ = model(x)

            _, measured_ms = benchmark_callable(_infer, warmup=warmup, repetitions=repetitions)
            stats = summarize_latencies(measured_ms, batch_size=1)
            rows.append({"threads": t, **stats})
    finally:
        torch.set_num_threads(original_threads)

    t1_mean = rows[0]["mean_ms"]
    for r in rows:
        r["speedup_vs_1"] = t1_mean / r["mean_ms"] if r["mean_ms"] > 0 else 0.0

    if save_outputs:
        csv_path = RESULTS_DIR / "task4_thread_scaling.csv"
        fieldnames = [
            "threads", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms",
            "min_ms", "max_ms", "throughput_sps", "speedup_vs_1",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        json_path = RESULTS_DIR / "task4_thread_scaling.json"
        with open(json_path, "w") as f:
            json.dump({"original_threads_restored": original_threads, "results": rows}, f, indent=2)

        plot_thread_scaling(
            [r["threads"] for r in rows],
            [r["speedup_vs_1"] for r in rows],
            PLOTS_DIR / "task4_thread_scaling.png",
        )
    return rows


if __name__ == "__main__":
    res = run_task4()
    for r in res:
        print(f"Threads {r['threads']}: mean={r['mean_ms']:.3f} ms, speedup={r['speedup_vs_1']:.2f}x")
