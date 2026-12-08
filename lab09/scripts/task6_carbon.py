"""Task 6: Energy and carbon estimation using CodeCarbon."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from codecarbon import EmissionsTracker
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab07.src.dataset import resolve_data_dir
from lab07.src.models import BaselineCNN
from lab09.src.utils import (
    RESULTS_DIR,
    ensure_dirs,
    load_baseline_cnn,
    set_seed,
)


def _has_passwordless_sudo() -> bool:
    try:
        res = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=2)
        return res.returncode == 0
    except Exception:
        return False


def _extract_tracker_data(tracker: EmissionsTracker) -> dict:
    data = getattr(tracker, "final_emissions_data", None)
    if data is None:
        return {}
    return {
        "duration_s": getattr(data, "duration", None),
        "emissions_kg": getattr(data, "emissions", None),
        "emissions_rate_kg_s": getattr(data, "emissions_rate", None),
        "cpu_power_w": getattr(data, "cpu_power", None),
        "gpu_power_w": getattr(data, "gpu_power", None),
        "ram_power_w": getattr(data, "ram_power", None),
        "cpu_energy_kwh": getattr(data, "cpu_energy", None),
        "gpu_energy_kwh": getattr(data, "gpu_energy", None),
        "ram_energy_kwh": getattr(data, "ram_energy", None),
        "energy_consumed_kwh": getattr(data, "energy_consumed", None),
        "country_name": getattr(data, "country_name", None),
        "country_iso_code": getattr(data, "country_iso_code", None),
        "region": getattr(data, "region", None),
        "cpu_model": getattr(data, "cpu_model", None),
        "tracking_mode": getattr(data, "tracking_mode", None),
    }


def run_task6(seed: int = 42, train_samples: int = 4096, infer_samples: int = 2000) -> dict:
    ensure_dirs()
    set_seed(seed)

    data_dir = resolve_data_dir(str(REPO_ROOT / "lab03" / "data"))
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = Subset(
        datasets.FashionMNIST(root=data_dir, train=True, download=False, transform=transform),
        range(train_samples),
    )
    test_ds = Subset(
        datasets.FashionMNIST(root=data_dir, train=False, download=False, transform=transform),
        range(infer_samples),
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    train_csv = RESULTS_DIR / "task6_codecarbon_train.csv"
    infer_csv = RESULTS_DIR / "task6_codecarbon_infer.csv"
    for p in (train_csv, infer_csv):
        if p.exists():
            p.unlink()

    can_use_powermetrics = _has_passwordless_sudo()
    tracker_kwargs = {} if can_use_powermetrics else {"default_cpu_power": 20}
    limitation_note = None
    if not can_use_powermetrics:
        limitation_note = (
            "Passwordless `sudo powermetrics` is unavailable in this non-interactive environment, "
            "so CodeCarbon fell back to modeled constant CPU power (default_cpu_power=20 W for "
            "Apple M2) plus modeled RAM power and regional grid carbon intensity rather than "
            "direct hardware telemetry."
        )

    # 1. Training run
    train_model = BaselineCNN()
    train_model.train()
    optimizer = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_tracker = EmissionsTracker(
        project_name="lab09_training",
        output_dir=str(RESULTS_DIR),
        output_file="task6_codecarbon_train.csv",
        save_to_file=True,
        tracking_mode="process",
        log_level="error",
        **tracker_kwargs,
    )
    train_tracker.start()

    t0 = time.perf_counter()
    for x, y in train_loader:
        optimizer.zero_grad()
        out = train_model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
    train_wall_s = time.perf_counter() - t0

    if train_tracker is not None:
        train_emissions = train_tracker.stop()
        train_info = _extract_tracker_data(train_tracker)
        train_info["stop_return_kg"] = train_emissions
    else:
        train_info = {"energy_consumed_kwh": None, "emissions_kg": None}
    train_info["wall_time_s"] = train_wall_s
    train_info["samples"] = train_samples

    # 2. Inference run
    infer_model = load_baseline_cnn()
    infer_tracker = EmissionsTracker(
        project_name="lab09_inference",
        output_dir=str(RESULTS_DIR),
        output_file="task6_codecarbon_infer.csv",
        save_to_file=True,
        tracking_mode="process",
        log_level="error",
        **tracker_kwargs,
    )
    infer_tracker.start()

    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, _ in test_loader:
            _ = infer_model(x)
    infer_wall_s = time.perf_counter() - t0

    if infer_tracker is not None:
        infer_emissions = infer_tracker.stop()
        infer_info = _extract_tracker_data(infer_tracker)
        infer_info["stop_return_kg"] = infer_emissions
    else:
        infer_info = {"energy_consumed_kwh": None, "emissions_kg": None}
    infer_info["wall_time_s"] = infer_wall_s
    infer_info["samples"] = infer_samples

    summary = {
        "codecarbon_powermetrics_available": can_use_powermetrics,
        "limitation_note": limitation_note,
        "training": train_info,
        "inference": infer_info,
    }
    with open(RESULTS_DIR / "task6_carbon_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_task6()
    print(json.dumps(res, indent=2))
