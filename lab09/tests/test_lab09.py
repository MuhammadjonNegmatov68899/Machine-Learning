"""Automated tests for Lab 9 benchmarking utilities and outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.scripts.task4_threads import get_thread_counts, run_task4
from lab09.src.utils import RESULTS_DIR, benchmark_callable, summarize_latencies


def test_benchmark_callable_and_summary():
    warmup_ms, measured_ms = benchmark_callable(lambda: sum(range(100)), warmup=5, repetitions=20)
    assert len(warmup_ms) == 5
    assert len(measured_ms) == 20
    stats = summarize_latencies(measured_ms, batch_size=4)
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
    assert stats["throughput_sps"] > 0.0


def test_thread_counts_within_system_limit():
    counts = get_thread_counts()
    assert len(counts) >= 1
    assert counts[0] == 1
    assert all(c >= 1 for c in counts)


def test_task4_restores_thread_count():
    before = torch.get_num_threads()
    run_task4(warmup=2, repetitions=5, seed=42, save_outputs=False)
    after = torch.get_num_threads()
    assert after == before


def test_expected_result_files_exist():
    expected = [
        "environment.json",
        "task2_latency_summary.json",
        "task3_throughput_scaling.json",
        "task4_thread_scaling.json",
        "task5_roofline_summary.json",
        "task6_carbon_summary.json",
        "task7_runtime_comparison.json",
    ]
    for name in expected:
        path = RESULTS_DIR / name
        assert path.exists(), f"Missing result file: {path}"
        with open(path) as f:
            data = json.load(f)
        assert data
