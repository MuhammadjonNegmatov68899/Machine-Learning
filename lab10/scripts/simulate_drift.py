"""Simulate input drift and demonstrate PSI-based alerting.

The script never modifies the Fashion-MNIST files or the model checkpoint. It
reads 500 official test images, evaluates the unchanged window, then applies
three distinct shifted windows (brightness increase, contrast reduction and
brightness decrease), writes monitoring JSONL events, and stores a structured
summary under ``lab10/results/``. The three-day retraining decision is derived
from those recorded PSI evaluations, never hardcoded.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab10.src.config import (  # noqa: E402
    ACCURACY_DROP_ALERT,
    DEFAULT_DRIFT_REFERENCE,
    DRIFT_CONSECUTIVE_DAYS,
    LAB08_REFERENCE_ACCURACY,
    LOGS_DIR,
    RESULTS_DIR,
)
from lab10.src.data import load_fmnist_split  # noqa: E402
from lab10.src.monitoring import (  # noqa: E402
    DriftMonitor,
    DriftReference,
    consecutive_alert_days,
    utc_now_iso,
)

WINDOW_SIZE = 500
MONITORING_LOG = LOGS_DIR / "monitoring.jsonl"
SIMULATION_RESULT = RESULTS_DIR / "drift_simulation.json"
BASE_DATE = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def _scenario(
    monitor: DriftMonitor,
    name: str,
    images: np.ndarray,
    description: str,
    observed_at: str,
) -> dict[str, Any]:
    record = monitor.evaluate(images, window_id=name, observed_at=observed_at, persist=True)
    record["description"] = description
    return record


def main() -> None:
    reference = DriftReference.load(DEFAULT_DRIFT_REFERENCE)
    monitor = DriftMonitor(reference=reference, log_path=MONITORING_LOG)

    MONITORING_LOG.parent.mkdir(parents=True, exist_ok=True)
    MONITORING_LOG.write_text("", encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    images, labels = load_fmnist_split(
        train=False,
        indices=list(range(WINDOW_SIZE)),
        batch_size=WINDOW_SIZE,
    )

    in_distribution = _scenario(
        monitor,
        "in_distribution",
        images,
        "Unmodified Fashion-MNIST test images (indices 0-499).",
        BASE_DATE.isoformat(),
    )
    brightness_shift = _scenario(
        monitor,
        "brightness_shift_+0.5",
        np.clip(images + 0.5, -1.0, 3.0),
        "Normalized pixel values shifted by +0.5 (simulated sensor brightness change).",
        (BASE_DATE + timedelta(days=1)).isoformat(),
    )
    contrast_reduction = _scenario(
        monitor,
        "contrast_reduction_x0.5",
        images * 0.5,
        "Normalized pixel values multiplied by 0.5 (simulated contrast loss).",
        (BASE_DATE + timedelta(days=2)).isoformat(),
    )
    negative_brightness_shift = _scenario(
        monitor,
        "brightness_shift_-0.5_clipped",
        np.clip(images - 0.5, -1.0, 3.0),
        "Normalized pixel values shifted by -0.5 and clipped to the serving range "
        "(simulated sensor darkening with saturation).",
        (BASE_DATE + timedelta(days=3)).isoformat(),
    )

    scenarios = [
        in_distribution,
        brightness_shift,
        contrast_reduction,
        negative_brightness_shift,
    ]
    drift_scenarios = [brightness_shift, contrast_reduction, negative_brightness_shift]
    daily_alerts = [bool(scenario["alert"]) for scenario in drift_scenarios]
    consecutive_trigger = consecutive_alert_days(daily_alerts, DRIFT_CONSECUTIVE_DAYS)
    accuracy_drop_threshold = LAB08_REFERENCE_ACCURACY * (1.0 - ACCURACY_DROP_ALERT)

    summary = {
        "generated_at": utc_now_iso(),
        "method": "Population Stability Index (PSI)",
        "psi_formula": "sum_i (P_i - Q_i) * ln(P_i / Q_i), epsilon-clipped and renormalized",
        "threshold": monitor.threshold,
        "alert_rule": f"psi > {monitor.threshold}",
        "reference": {
            "path": "lab10/results/drift_reference.json",
            "source": reference.source,
            "n_images": reference.n_images,
            "pixel_mean": reference.pixel_mean,
            "pixel_std": reference.pixel_std,
            "bins": len(reference.bin_edges) - 1,
            "bin_edges": [reference.bin_edges[0], reference.bin_edges[-1]],
        },
        "window_size": WINDOW_SIZE,
        "test_indices": [0, WINDOW_SIZE - 1],
        "test_label_distribution": {
            str(int(label)): int((labels == label).sum()) for label in np.unique(labels)
        },
        "scenarios": scenarios,
        "alerts_detected": [
            scenario["window_id"] for scenario in scenarios if scenario["alert"]
        ],
        "daily_alert_sequence": {
            "days": [
                (BASE_DATE + timedelta(days=offset)).date().isoformat()
                for offset in (1, 2, 3)
            ],
            "source_windows": [scenario["window_id"] for scenario in drift_scenarios],
            "observed_psi": [scenario["psi"] for scenario in drift_scenarios],
            "alerts": daily_alerts,
            "alerts_derived_from_records": True,
            "consecutive_alert_days": consecutive_trigger,
            "required_consecutive_days": DRIFT_CONSECUTIVE_DAYS,
            "retraining_recommended": consecutive_trigger,
            "automatic_retraining": False,
            "requires_human_approval": True,
            "comment": (
                "The three consecutive alert flags are derived from the measured PSI "
                "records for the brightness increase, contrast reduction and brightness "
                "decrease windows; the unmodified baseline is not part of this sequence."
            ),
        },
        "accuracy_drop_policy": {
            "interpretation": "relative drop from the verified Lab 8 baseline accuracy",
            "baseline_accuracy": LAB08_REFERENCE_ACCURACY,
            "relative_threshold": ACCURACY_DROP_ALERT,
            "minimum_acceptable_accuracy": round(accuracy_drop_threshold, 6),
            "comment": (
                "The 5% policy is applied as a relative accuracy drop, i.e. accuracy below "
                "0.9016 * 0.95 = 0.85652; the 0.02 regression tolerance is a separate "
                "absolute threshold used by pytest."
            ),
        },
        "monitoring_log": "lab10/logs/monitoring.jsonl",
    }

    with SIMULATION_RESULT.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Reference: mean={reference.pixel_mean:.4f} std={reference.pixel_std:.4f}")
    for scenario in scenarios:
        print(
            f"{scenario['window_id']:<30} mean={scenario['input_mean']: .6f} "
            f"PSI={scenario['psi']:.4f} threshold={scenario['threshold']:.2f} "
            f"alert={scenario['alert']}"
        )
    print(f"Alerts detected: {summary['alerts_detected']}")
    print(f"Daily alerts derived from records: {daily_alerts}")
    print(f"Consecutive three-day trigger: {consecutive_trigger}")
    print(f"Wrote {SIMULATION_RESULT}")
    print(f"Wrote {MONITORING_LOG}")


if __name__ == "__main__":
    main()
