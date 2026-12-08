"""Automated tests for Lab 9 benchmarking utilities and committed results.

These tests are intentionally lightweight:
- they never run a real benchmark experiment;
- they never write to ``lab09/results/`` or ``lab09/plots/``;
- they validate formulas, schemas, and consistency of the committed evidence.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.scripts.task4_threads import get_thread_counts, run_task4
from lab09.src.utils import (
    RESULTS_DIR,
    benchmark_callable,
    summarize_latencies,
)

LATENCY_KEYS = {"p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "throughput_sps"}


def _load_json(name: str):
    with open(RESULTS_DIR / name) as f:
        return json.load(f)


def _load_csv(name: str):
    with open(RESULTS_DIR / name, newline="") as f:
        return list(csv.DictReader(f))


# --- metric helpers ---------------------------------------------------------


def test_benchmark_callable_and_summary():
    warmup_ms, measured_ms = benchmark_callable(lambda: sum(range(100)), warmup=5, repetitions=20)
    assert len(warmup_ms) == 5
    assert len(measured_ms) == 20
    stats = summarize_latencies(measured_ms, batch_size=4)
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
    assert stats["throughput_sps"] > 0.0


def test_percentiles_match_numpy_definition():
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    stats = summarize_latencies(data, batch_size=1)
    assert stats["p50_ms"] == pytest.approx(np.percentile(data, 50))
    assert stats["p95_ms"] == pytest.approx(np.percentile(data, 95))
    assert stats["p99_ms"] == pytest.approx(np.percentile(data, 99))
    assert stats["mean_ms"] == pytest.approx(np.mean(data))
    assert stats["std_ms"] == pytest.approx(np.std(data, ddof=1))


def test_throughput_formula_and_batch_scaling():
    stats = summarize_latencies([2.0] * 10, batch_size=1)
    assert stats["throughput_sps"] == pytest.approx(10 / 0.02)

    stats_b4 = summarize_latencies([2.0] * 10, batch_size=4)
    assert stats_b4["throughput_sps"] == pytest.approx(4 * stats["throughput_sps"])


def test_speedup_formula_from_committed_task4():
    data = _load_json("task4_thread_scaling.json")["results"]
    base = next(r for r in data if r["threads"] == 1)["mean_ms"]
    for row in data:
        assert row["speedup_vs_1"] == pytest.approx(base / row["mean_ms"], rel=1e-9)


def test_roofline_formulas():
    matmul = _load_json("task5_roofline_summary.json")["matmul"]
    for row in matmul:
        n = row["n"]
        expected_mean = (2.0 * n**3) / (row["mean_ms"] / 1000.0) / 1e9
        expected_p50 = (2.0 * n**3) / (row["p50_ms"] / 1000.0) / 1e9
        assert row["achieved_gflops_mean"] == pytest.approx(expected_mean, rel=1e-9)
        assert row["achieved_gflops_p50"] == pytest.approx(expected_p50, rel=1e-9)
        assert row["arithmetic_intensity_flop_per_byte"] == pytest.approx(2.0 * n**3 / (12.0 * n**2))

    add = _load_json("task5_roofline_summary.json")["elementwise_add"]
    total_bytes = 3.0 * 4.0 * add["N"]
    assert add["achieved_gbps_mean"] == pytest.approx(total_bytes / (add["mean_ms"] / 1000.0) / 1e9, rel=1e-9)
    assert add["achieved_gbps_p50"] == pytest.approx(total_bytes / (add["p50_ms"] / 1000.0) / 1e9, rel=1e-9)
    assert add["arithmetic_intensity_flop_per_byte"] == pytest.approx(1.0 / 12.0)


def test_task5_uses_consistent_repetitions():
    summary = _load_json("task5_roofline_summary.json")
    reps = {row["repetitions"] for row in summary["matmul"]}
    reps.add(summary["elementwise_add"]["repetitions"])
    assert len(reps) == 1, f"Inconsistent repetition counts in Task 5: {reps}"


# --- thread scaling ---------------------------------------------------------


def test_thread_counts_within_system_limit():
    counts = get_thread_counts()
    assert len(counts) >= 1
    assert counts[0] == 1
    assert all(c >= 1 for c in counts)
    assert counts == sorted(set(counts))
    assert max(counts) <= (os.cpu_count() or 1)


def test_thread_counts_deduplicate_max():
    counts = get_thread_counts()
    assert len(counts) == len(set(counts))
    if (os.cpu_count() or 1) == 8:
        assert counts == [1, 2, 4, 8]


def test_task4_restores_thread_count():
    before = torch.get_num_threads()
    run_task4(warmup=2, repetitions=5, seed=42, save_outputs=False)
    after = torch.get_num_threads()
    assert after == before


def test_task4_committed_results_restore_record():
    payload = _load_json("task4_thread_scaling.json")
    assert payload["original_threads_restored"] >= 1
    assert [r["threads"] for r in payload["results"]] == get_thread_counts()


# --- result files, schema, and cross-format consistency ---------------------


def test_expected_result_files_exist():
    expected = [
        "environment.json",
        "task2_latency_summary.json",
        "task2_latency_raw.csv",
        "task3_throughput_scaling.json",
        "task3_throughput_scaling.csv",
        "task4_thread_scaling.json",
        "task4_thread_scaling.csv",
        "task5_matmul_roofline.csv",
        "task5_roofline_summary.json",
        "task6_carbon_summary.json",
        "task6_codecarbon_train.csv",
        "task6_codecarbon_infer.csv",
        "task7_runtime_comparison.json",
        "task7_runtime_comparison.csv",
    ]
    for name in expected:
        path = RESULTS_DIR / name
        assert path.exists(), f"Missing result file: {path}"


def test_expected_plots_exist():
    plots_dir = REPO_ROOT / "lab09" / "plots"
    for name in [
        "task2_latency_histogram.png",
        "task3_throughput_scaling.png",
        "task4_thread_scaling.png",
        "task5_roofline.png",
        "task7_runtime_comparison.png",
    ]:
        path = plots_dir / name
        assert path.exists() and path.stat().st_size > 0, f"Missing/empty plot: {path}"


def test_task2_raw_csv_separates_warmup_and_measured():
    rows = _load_csv("task2_latency_raw.csv")
    phases = [r["phase"] for r in rows]
    assert phases.count("warmup") == 10
    assert phases.count("measured") == 100
    summary = _load_json("task2_latency_summary.json")
    measured = [float(r["latency_ms"]) for r in rows if r["phase"] == "measured"]
    stats = summarize_latencies(measured)
    for key in ("p50_ms", "p95_ms", "p99_ms", "mean_ms"):
        assert summary[key] == pytest.approx(stats[key], rel=1e-6)
    assert summary["cold_start_first_ms"] == pytest.approx(float(rows[0]["latency_ms"]), abs=1e-6)


def test_task3_batch_sizes_and_csv_json_agree():
    rows = _load_csv("task3_throughput_scaling.csv")
    payload = _load_json("task3_throughput_scaling.json")
    expected = [1, 2, 4, 8, 16, 32, 64, 128]
    assert [int(r["batch_size"]) for r in rows] == expected
    assert [r["batch_size"] for r in payload] == expected
    for csv_row, json_row in zip(rows, payload):
        assert float(csv_row["throughput_sps"]) == pytest.approx(json_row["throughput_sps"], rel=1e-6)
        assert float(csv_row["p50_ms"]) == pytest.approx(json_row["p50_ms"], rel=1e-6)


def test_task4_csv_json_agree():
    rows = _load_csv("task4_thread_scaling.csv")
    payload = _load_json("task4_thread_scaling.json")
    assert [int(r["threads"]) for r in rows] == [r["threads"] for r in payload["results"]]
    for csv_row, json_row in zip(rows, payload["results"]):
        assert float(csv_row["speedup_vs_1"]) == pytest.approx(json_row["speedup_vs_1"], rel=1e-6)


def test_latency_records_have_consistent_schema():
    for name in ("task2_latency_summary.json",):
        payload = _load_json(name)
        assert LATENCY_KEYS.issubset(payload.keys())
    for row in _load_json("task3_throughput_scaling.json"):
        assert LATENCY_KEYS.issubset(row.keys())
    for row in _load_json("task4_thread_scaling.json")["results"]:
        assert LATENCY_KEYS.issubset(row.keys())


def test_task6_training_and_inference_measured_separately():
    payload = _load_json("task6_carbon_summary.json")
    train, infer = payload["training"], payload["inference"]
    assert train["samples"] == 4096 and infer["samples"] == 2000
    for run in (train, infer):
        assert run["energy_consumed_kwh"] is not None and run["energy_consumed_kwh"] > 0
        assert run["emissions_kg"] is not None and run["emissions_kg"] > 0
    assert train["energy_consumed_kwh"] != infer["energy_consumed_kwh"]


def test_task6_csv_matches_json_summary_run():
    payload = _load_json("task6_carbon_summary.json")
    train_rows = _load_csv("task6_codecarbon_train.csv")
    infer_rows = _load_csv("task6_codecarbon_infer.csv")
    assert len(train_rows) == 1 and len(infer_rows) == 1
    assert float(train_rows[0]["duration"]) == pytest.approx(payload["training"]["duration_s"], rel=1e-9)
    assert float(train_rows[0]["energy_consumed"]) == pytest.approx(
        payload["training"]["energy_consumed_kwh"], rel=1e-9
    )
    assert float(infer_rows[0]["duration"]) == pytest.approx(payload["inference"]["duration_s"], rel=1e-9)
    assert float(infer_rows[0]["energy_consumed"]) == pytest.approx(
        payload["inference"]["energy_consumed_kwh"], rel=1e-9
    )


def test_task6_power_fallback_is_documented():
    payload = _load_json("task6_carbon_summary.json")
    if not payload["codecarbon_powermetrics_available"]:
        assert payload["limitation_note"]
        assert "powermetrics" in payload["limitation_note"].lower()


def test_task7_numerical_agreement_and_comparison_fields():
    payload = _load_json("task7_runtime_comparison.json")
    assert payload["numerical_agreement"]["max_abs_diff"] < 1e-3
    assert payload["numerical_agreement"]["allclose_rtol1e4_atol1e5"] is True
    comparison = payload["comparison"]
    expected_d = abs(comparison["mean_diff_ms_pt_minus_ort"]) / comparison["pooled_std_ms"]
    assert comparison["cohens_d"] == pytest.approx(expected_d, rel=1e-9)
    assert comparison["exceeds_run_to_run_variation"] == (
        abs(comparison["mean_diff_ms_pt_minus_ort"]) > comparison["pooled_std_ms"]
    )


def test_task7_csv_json_agree():
    rows = {r["runtime"]: r for r in _load_csv("task7_runtime_comparison.csv")}
    payload = _load_json("task7_runtime_comparison.json")
    for name in ("pytorch", "onnxruntime"):
        for key in ("p50_ms", "p95_ms", "p99_ms"):
            assert float(rows[name][key]) == pytest.approx(payload[name][key], rel=1e-5)


# --- report integrity -------------------------------------------------------


def test_report_has_required_sections():
    report = (REPO_ROOT / "lab09" / "reports" / "report.md").read_text()
    required = [
        "Introduction and Objective",
        "Hardware and Software Environment",
        "Task 1 — Benchmark Protocol",
        "Task 2 — Single-Sample Latency",
        "Task 3 — Throughput Scaling",
        "Task 4 — CPU Thread Scaling",
        "Task 5 — Roofline-Style Experiment",
        "Task 6 — Energy and Carbon Estimation",
        "Task 7 — PyTorch vs. ONNX Runtime",
        "Limitations",
        "Conclusions",
        "Reproduction",
        "References",
    ]
    for heading in required:
        assert heading in report, f"Missing report section: {heading}"


def test_report_does_not_claim_unmeasured_cache_causation():
    report = (REPO_ROOT / "lab09" / "reports" / "report.md").read_text().lower()
    assert "were not directly measured" in report
    assert "likely compute-bound" in report
    assert "likely memory-bound" in report


def test_report_does_not_claim_welch_test():
    report = (REPO_ROOT / "lab09" / "reports" / "report.md").read_text().lower()
    assert "welch's t-test would violate" in report or "no hypothesis test was performed" in report


def test_report_references_have_urls():
    report = (REPO_ROOT / "lab09" / "reports" / "report.md").read_text()
    assert "support.apple.com/en-us/111346" in report
    assert "accessed 2026-12-08" in report


def test_protocol_documents_parameters():
    protocol = (REPO_ROOT / "lab09" / "reports" / "benchmark_protocol.md").read_text()
    for token in ("Warm-up", "Repetitions", "seed", "Chapter 12.4"):
        assert token in protocol, f"Protocol missing: {token}"
