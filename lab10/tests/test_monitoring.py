"""Unit tests for PSI drift detection and safe request logging."""

from __future__ import annotations

import json

import numpy as np
import pytest

from lab10.src.config import PSI_ALERT_THRESHOLD
from lab10.src.monitoring import (
    DriftMonitor,
    DriftReference,
    compute_psi,
    consecutive_alert_days,
    default_bin_edges,
    histogram_proportions,
    record_request,
)


@pytest.fixture
def reference(sample_images) -> DriftReference:
    images, _ = sample_images
    edges = default_bin_edges()
    proportions = histogram_proportions(images.reshape(-1), edges)
    return DriftReference(
        bin_edges=[float(value) for value in edges],
        proportions=[float(value) for value in proportions],
        n_images=len(images),
        pixel_mean=float(images.mean()),
        pixel_std=float(images.std()),
        source="unit-test sample",
        preprocessing="ToTensor + Normalize",
        created_at="2026-12-08T00:00:00+00:00",
    )


def test_psi_is_zero_for_identical_distributions(reference):
    assert compute_psi(reference.proportions, reference.proportions) == pytest.approx(0.0, abs=1e-12)


def test_psi_detects_brightness_shift(sample_images, reference):
    images, _ = sample_images
    shifted = images + 3.0
    observed = histogram_proportions(shifted.reshape(-1), np.asarray(reference.bin_edges))
    assert compute_psi(reference.proportions, observed) > PSI_ALERT_THRESHOLD


def test_psi_handles_empty_and_zero_bins():
    expected = [0.0, 1.0, 0.0]
    actual = [0.5, 0.0, 0.5]
    value = compute_psi(expected, actual)
    assert np.isfinite(value)
    assert value > 0.0


def test_psi_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        compute_psi([0.5, 0.5], [0.2, 0.3, 0.5])


def test_histogram_proportions_sum_to_one(sample_images):
    images, _ = sample_images
    proportions = histogram_proportions(images.reshape(-1), default_bin_edges())
    assert proportions.sum() == pytest.approx(1.0)
    assert len(proportions) == 40


def test_histogram_rejects_empty_values():
    with pytest.raises(ValueError):
        histogram_proportions(np.array([]), default_bin_edges())


def test_reference_roundtrip(reference):
    restored = DriftReference.from_dict(reference.to_dict())
    assert restored.bin_edges == reference.bin_edges
    assert restored.proportions == reference.proportions
    assert restored.n_images == reference.n_images


def test_monitor_logs_alert(tmp_path, sample_images, reference):
    images, _ = sample_images
    log_path = tmp_path / "monitoring.jsonl"
    monitor = DriftMonitor(reference=reference, log_path=log_path)

    normal = monitor.evaluate(images, window_id="normal")
    drifted = monitor.evaluate(images + 3.0, window_id="drifted")

    assert normal["psi"] < drifted["psi"]
    assert drifted["alert"] is True
    assert drifted["psi"] > PSI_ALERT_THRESHOLD
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [record["window_id"] for record in records] == ["normal", "drifted"]
    assert records[-1]["alert"] is True


def test_monitor_rejects_invalid_window(reference):
    monitor = DriftMonitor(reference=reference)
    with pytest.raises(ValueError, match="shape"):
        monitor.evaluate(np.zeros((4, 28, 27), dtype=np.float32), persist=False)


def test_consecutive_alert_days_requires_last_three():
    assert consecutive_alert_days([False, True, True, True], required=3) is True
    assert consecutive_alert_days([True, True, False], required=3) is False
    assert consecutive_alert_days([True, True], required=3) is False


def test_record_request_contains_required_fields_without_raw_image(tmp_path, sample_images):
    images, _ = sample_images
    log_path = tmp_path / "requests.jsonl"
    record = record_request(
        log_path,
        image=images[0],
        predicted_class=4,
        confidence=0.91,
        latency_ms=2.5,
    )
    assert record["prediction"] == 4
    assert record["confidence"] == pytest.approx(0.91)
    assert record["latency_ms"] == pytest.approx(2.5)
    assert len(record["input_hash"]) == 64
    assert len(record["pixel_histogram"]) == 40
    assert "image" not in record

    stored = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert stored == record
