"""Main runner for all Lab 9 tasks (Tasks 2-7)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab09.scripts.task2_latency import run_task2
from lab09.scripts.task3_throughput import run_task3
from lab09.scripts.task4_threads import run_task4
from lab09.scripts.task5_roofline import run_task5
from lab09.scripts.task6_carbon import run_task6
from lab09.scripts.task7_onnx_vs_pytorch import run_task7
from lab09.src.utils import RESULTS_DIR, ensure_dirs, get_env_metadata


def main() -> None:
    ensure_dirs()
    env = get_env_metadata()
    with open(RESULTS_DIR / "environment.json", "w") as f:
        json.dump(env, f, indent=2)

    print("Running Task 2: Single-sample latency...")
    run_task2()
    print("Running Task 3: Throughput scaling...")
    run_task3()
    print("Running Task 4: CPU thread scaling...")
    run_task4()
    print("Running Task 5: Roofline-style experiment...")
    run_task5()
    print("Running Task 6: Energy and carbon estimation...")
    run_task6()
    print("Running Task 7: PyTorch vs ONNX Runtime...")
    run_task7()
    print("All Lab 9 tasks completed successfully.")


if __name__ == "__main__":
    main()
