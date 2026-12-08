"""Task 5: Roofline-style experiment (MatMul FLOP/s and Element-wise Add Bandwidth)."""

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

from lab09.src.plotting import plot_roofline_experiment
from lab09.src.utils import (
    PLOTS_DIR,
    RESULTS_DIR,
    benchmark_callable,
    ensure_dirs,
    set_seed,
    summarize_latencies,
)

MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_N = 10_000_000  # 10M FP32 elements (~40 MB per tensor, 120 MB total traffic)


def run_task5(
    sizes: List[int] = MATMUL_SIZES,
    add_n: int = ADD_N,
    warmup: int = 10,
    seed: int = 42,
) -> dict:
    ensure_dirs()
    set_seed(seed)

    matmul_rows = []
    for n in sizes:
        reps = 100
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)

        def _mm() -> None:
            _ = torch.matmul(a, b)

        _, measured_ms = benchmark_callable(_mm, warmup=warmup, repetitions=reps)
        stats = summarize_latencies(measured_ms, batch_size=1)
        mean_s = stats["mean_ms"] / 1000.0
        p50_s = stats["p50_ms"] / 1000.0
        flops = 2.0 * (n ** 3)
        achieved_gflops_mean = (flops / mean_s) / 1e9
        achieved_gflops_p50 = (flops / p50_s) / 1e9
        arithmetic_intensity = flops / (3.0 * 4.0 * (n ** 2))  # FLOPs per byte (3 matrices)
        matmul_rows.append({
            "n": n,
            "repetitions": reps,
            "mean_ms": stats["mean_ms"],
            "p50_ms": stats["p50_ms"],
            "p95_ms": stats["p95_ms"],
            "achieved_gflops_mean": achieved_gflops_mean,
            "achieved_gflops_p50": achieved_gflops_p50,
            "arithmetic_intensity_flop_per_byte": arithmetic_intensity,
        })

    # Element-wise addition
    x = torch.randn(add_n, dtype=torch.float32)
    y = torch.randn(add_n, dtype=torch.float32)

    def _add() -> None:
        _ = x + y

    _, add_ms = benchmark_callable(_add, warmup=warmup, repetitions=100)
    add_stats = summarize_latencies(add_ms, batch_size=1)
    add_mean_s = add_stats["mean_ms"] / 1000.0
    add_p50_s = add_stats["p50_ms"] / 1000.0
    total_bytes = 3.0 * 4.0 * add_n
    add_gbps_mean = (total_bytes / add_mean_s) / 1e9
    add_gbps_p50 = (total_bytes / add_p50_s) / 1e9
    add_ai = add_n / total_bytes  # 1/12 FLOP/byte

    add_result = {
        "N": add_n,
        "repetitions": 100,
        "mean_ms": add_stats["mean_ms"],
        "p50_ms": add_stats["p50_ms"],
        "p95_ms": add_stats["p95_ms"],
        "achieved_gbps_mean": add_gbps_mean,
        "achieved_gbps_p50": add_gbps_p50,
        "arithmetic_intensity_flop_per_byte": add_ai,
    }

    csv_path = RESULTS_DIR / "task5_matmul_roofline.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matmul_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matmul_rows)

    summary = {"matmul": matmul_rows, "elementwise_add": add_result}
    with open(RESULTS_DIR / "task5_roofline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_roofline_experiment(
        [r["n"] for r in matmul_rows],
        [r["achieved_gflops_p50"] for r in matmul_rows],
        add_gbps_p50,
        PLOTS_DIR / "task5_roofline.png",
    )
    return summary


if __name__ == "__main__":
    res = run_task5()
    for r in res["matmul"]:
        print(f"MatMul {r['n']:4d}: {r['achieved_gflops_p50']:.2f} GFLOP/s (p50={r['p50_ms']:.3f} ms)")
    a = res["elementwise_add"]
    print(f"ElemAdd N={a['N']}: {a['achieved_gbps_p50']:.2f} GB/s (p50={a['p50_ms']:.3f} ms)")
