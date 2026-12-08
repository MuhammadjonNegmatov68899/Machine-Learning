"""Run Locust against the real FastAPI service at 1, 10, 50 and 100 users."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab10.src.config import (  # noqa: E402
    MODEL_ID,
    PLOTS_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
)

CONCURRENCY_LEVELS = [1, 10, 50, 100]
RUN_DURATION_SECONDS = 20
SPAWN_RATE = {1: 1, 10: 5, 50: 10, 100: 20}
RESULTS_CSV = RESULTS_DIR / "load_test_results.csv"
SUMMARY_JSON = RESULTS_DIR / "load_test_summary.json"
REPORT_MD = REPORTS_DIR / "load_test_report.md"
PLOT_PNG = PLOTS_DIR / "load_test_latency.png"
LOCUSTFILE = REPO_ROOT / "lab10" / "locustfile.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_service(base_url: str, timeout: float = 60.0) -> float:
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        try:
            response = requests.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200 and response.json().get("model_loaded"):
                return time.perf_counter() - start
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Service at {base_url} did not become ready within {timeout:.0f}s")


def _parse_locust_stats(prefix: Path) -> dict[str, Any]:
    stats_path = Path(f"{prefix}_stats.csv")
    if not stats_path.exists():
        raise FileNotFoundError(f"Locust stats file is missing: {stats_path}")
    with stats_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    aggregated = next((row for row in rows if row.get("Name") == "Aggregated"), None)
    if aggregated is None:
        raise ValueError(f"No Aggregated row in {stats_path}")

    def _float(key: str) -> float:
        return float(aggregated[key])

    request_count = int(float(aggregated["Request Count"]))
    failure_count = int(float(aggregated["Failure Count"]))
    return {
        "requests": request_count,
        "failures": failure_count,
        "error_rate_percent": round(100.0 * failure_count / request_count, 4) if request_count else 0.0,
        "requests_per_second": round(_float("Requests/s"), 4),
        "p50_ms": round(_float("50%"), 4),
        "p95_ms": round(_float("95%"), 4),
        "p99_ms": round(_float("99%"), 4),
        "average_ms": round(_float("Average Response Time"), 4),
        "max_ms": round(_float("Max Response Time"), 4),
    }


def _offline_reference() -> dict[str, Any]:
    path = REPO_ROOT / "lab09" / "results" / "task7_runtime_comparison.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    pytorch = payload.get("pytorch", {})
    return {
        "source": "lab09/results/task7_runtime_comparison.json",
        "pytorch_p50_ms": pytorch.get("p50_ms"),
        "pytorch_p95_ms": pytorch.get("p95_ms"),
        "pytorch_p99_ms": pytorch.get("p99_ms"),
        "note": "Offline single-process inference; excludes HTTP, JSON and validation overhead.",
    }


def _write_csv(rows: list[dict[str, Any]]) -> None:
    fields = [
        "users",
        "spawn_rate",
        "duration_seconds",
        "requests",
        "failures",
        "error_rate_percent",
        "requests_per_second",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "average_ms",
        "max_ms",
    ]
    with RESULTS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _write_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines = [
        "# Lab 10 — Locust Load Test Report",
        "",
        f"- Service: `lab10.src.app:app` (`{summary['model_id']}`)",
        f"- Host: `{summary['host']}`",
        f"- Duration per level: {RUN_DURATION_SECONDS}s",
        "- Scenario: `POST /predict` with one normalized 28×28 image per request",
        "- Spawn rates (users/s): " + ", ".join(f"{u}→{SPAWN_RATE[u]}" for u in CONCURRENCY_LEVELS),
        "",
        "## Measured results",
        "",
        "| Users | Requests | Failures | Error rate (%) | RPS | p50 (ms) | p95 (ms) | p99 (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['users']} | {row.get('requests', 'n/a')} | {row.get('failures', 'n/a')} | "
            f"{row.get('error_rate_percent', 'n/a')} | {row.get('requests_per_second', 'n/a')} | "
            f"{row.get('p50_ms', 'n/a')} | {row.get('p95_ms', 'n/a')} | {row.get('p99_ms', 'n/a')} |"
        )

    single_row = next((row for row in rows if row["users"] == 1 and "p50_ms" in row), None)
    ten_row = next((row for row in rows if row["users"] == 10 and "p50_ms" in row), None)
    if single_row and ten_row:
        relation = "higher" if single_row["p50_ms"] > ten_row["p50_ms"] else "not higher"
        lines.extend(
            [
                "",
                f"The 1-user p50 ({single_row['p50_ms']:.1f} ms) is {relation} than "
                f"the 10-user p50 ({ten_row['p50_ms']:.1f} ms). This is reported as "
                "an observation, not a measured causal effect. Possible causes "
                "include connection/thread-pool warm-up, CPU scheduling, "
                "operating-system noise and short-run sampling variability; this "
                "run did not instrument them. Locust `wait_time` controls request "
                "pacing and is not part of the measured HTTP response time.",
            ]
        )

    offline = summary.get("offline_reference", {})
    if offline:
        lines.extend(
            [
                "",
                "## Comparison with offline Lab 9 inference",
                "",
                "| Measurement | p50 (ms) | p95 (ms) | p99 (ms) |",
                "| --- | ---: | ---: | ---: |",
                "| Lab 9 offline PyTorch | "
                f"{offline.get('pytorch_p50_ms', 0):.4f} | "
                f"{offline.get('pytorch_p95_ms', 0):.4f} | "
                f"{offline.get('pytorch_p99_ms', 0):.4f} |",
            ]
        )
        single = next((row for row in rows if row["users"] == 1), None)
        if single:
            lines.append(
                f"| Lab 10 online API, 1 user | {single['p50_ms']:.4f} | "
                f"{single['p95_ms']:.4f} | {single['p99_ms']:.4f} |"
            )
        lines.extend(
            [
                "",
                "Online latency is not identical to offline model inference. It additionally includes "
                "HTTP parsing, JSON serialization/deserialization, Pydantic validation, request "
                "logging, thread-pool dispatch and response construction. The 1-user run is the "
                "closest comparison; higher concurrency adds queueing on the single uvicorn process.",
            ]
        )

    lines.extend(
        [
            "",
            "## Observations",
            "",
            f"- All levels completed: {summary.get('all_levels_completed')}",
            f"- Total requests: {summary.get('total_requests')}",
            f"- Total failures: {summary.get('total_failures')}",
            "- Load was generated against the real service; no latency values were fabricated.",
            "- The server was started and stopped by `lab10/scripts/run_load_tests.py`.",
            "",
            "## Reproduction",
            "",
            "```bash",
            ".venv/bin/python lab10/scripts/run_load_tests.py",
            "```",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def _write_plot(rows: list[dict[str, Any]]) -> None:
    completed = [row for row in rows if "p50_ms" in row]
    if not completed:
        return
    users = [row["users"] for row in completed]
    fig, (latency_ax, throughput_ax) = plt.subplots(1, 2, figsize=(12, 4.5))
    for metric, label in (("p50_ms", "p50"), ("p95_ms", "p95"), ("p99_ms", "p99")):
        latency_ax.plot(users, [row[metric] for row in completed], marker="o", label=label)
    latency_ax.set_xlabel("Concurrent users")
    latency_ax.set_ylabel("Latency (ms)")
    latency_ax.set_title("API latency vs concurrency")
    latency_ax.set_xscale("log")
    latency_ax.set_xticks(users)
    latency_ax.set_xticklabels([str(user) for user in users])
    latency_ax.grid(alpha=0.3)
    latency_ax.legend()

    throughput_ax.plot(
        users,
        [row["requests_per_second"] for row in completed],
        marker="o",
        color="tab:green",
    )
    throughput_ax.set_xlabel("Concurrent users")
    throughput_ax.set_ylabel("Requests per second")
    throughput_ax.set_title("Throughput vs concurrency")
    throughput_ax.set_xscale("log")
    throughput_ax.set_xticks(users)
    throughput_ax.set_xticklabels([str(user) for user in users])
    throughput_ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PNG, dpi=160)
    plt.close(fig)


def main() -> None:
    for directory in (RESULTS_DIR, REPORTS_DIR, PLOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    port = _free_port()
    host = f"http://127.0.0.1:{port}"
    request_log = RESULTS_DIR / "load_test_requests.jsonl"
    if request_log.exists():
        request_log.unlink()
    uvicorn_log = RESULTS_DIR / "uvicorn_load_test.log"

    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "LAB10_TORCH_THREADS": env.get("LAB10_TORCH_THREADS", "1"),
            "LAB10_REQUEST_LOG": str(request_log),
            "LAB10_MONITORING_LOG": str(RESULTS_DIR / "load_test_monitoring.jsonl"),
        }
    )

    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lab10.src.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=uvicorn_log.open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )

    rows: list[dict[str, Any]] = []
    startup_seconds = 0.0
    try:
        startup_seconds = _wait_for_service(host)
        print(f"Service ready at {host} in {startup_seconds:.2f}s")

        payloads_path = RESULTS_DIR / "locust_payloads.json"
        if not payloads_path.exists():
            from lab10.src.data import load_fmnist_split

            images, _ = load_fmnist_split(train=False, indices=list(range(20)), batch_size=20)
            payloads = [{"image": image.astype("float32").tolist()} for image in images]
            payloads_path.write_text(json.dumps(payloads), encoding="utf-8")
        locust_env = env.copy()
        locust_env["LAB10_LOCUST_PAYLOADS"] = str(payloads_path)

        for users in CONCURRENCY_LEVELS:
            prefix = RESULTS_DIR / f"locust_u{users}"
            print(f"Running Locust: users={users} spawn_rate={SPAWN_RATE[users]}")
            command = [
                sys.executable,
                "-m",
                "locust",
                "-f",
                str(LOCUSTFILE),
                "--headless",
                "--only-summary",
                "--host",
                host,
                "--users",
                str(users),
                "--spawn-rate",
                str(SPAWN_RATE[users]),
                "--run-time",
                f"{RUN_DURATION_SECONDS}s",
                f"--csv={prefix}",
                "--loglevel",
                "WARNING",
                "--exit-code-on-error",
                "0",
            ]
            completed = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                env=locust_env,
                capture_output=True,
                text=True,
                timeout=RUN_DURATION_SECONDS + 90,
            )
            (RESULTS_DIR / f"locust_u{users}.log").write_text(
                completed.stdout + "\n" + completed.stderr, encoding="utf-8"
            )
            try:
                stats = _parse_locust_stats(prefix)
            except (FileNotFoundError, ValueError) as exc:
                rows.append(
                    {
                        "users": users,
                        "spawn_rate": SPAWN_RATE[users],
                        "duration_seconds": RUN_DURATION_SECONDS,
                        "error": str(exc),
                    }
                )
                print(f"  failed to collect stats: {exc}")
                continue
            row = {
                "users": users,
                "spawn_rate": SPAWN_RATE[users],
                "duration_seconds": RUN_DURATION_SECONDS,
                **stats,
            }
            rows.append(row)
            print(
                f"  requests={row['requests']} failures={row['failures']} "
                f"rps={row['requests_per_second']} p50={row['p50_ms']} "
                f"p95={row['p95_ms']} p99={row['p99_ms']}"
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)

    completed_rows = [row for row in rows if "p50_ms" in row]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "host": host,
        "duration_seconds_per_level": RUN_DURATION_SECONDS,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "spawn_rates": SPAWN_RATE,
        "server_startup_seconds": round(startup_seconds, 4),
        "levels": rows,
        "all_levels_completed": len(completed_rows) == len(CONCURRENCY_LEVELS),
        "total_requests": int(sum(row.get("requests", 0) for row in completed_rows)),
        "total_failures": int(sum(row.get("failures", 0) for row in completed_rows)),
        "offline_reference": _offline_reference(),
        "notes": [
            "One uvicorn process; no reverse proxy or external load balancer.",
            "Torch intra-op threads set to 1; uvicorn uses the Starlette thread pool for sync endpoints.",
            "Latency includes HTTP, JSON serialization, Pydantic validation, inference and request logging.",
        ],
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(rows)
    _write_report(rows, summary)
    _write_plot(rows)
    print(f"Wrote {RESULTS_CSV}")
    print(f"Wrote {SUMMARY_JSON}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {PLOT_PNG}")


if __name__ == "__main__":
    main()