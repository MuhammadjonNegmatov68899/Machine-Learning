"""Request logging, input statistics and PSI-based drift detection for Lab 10.

The drift metric is the Population Stability Index (PSI):

    PSI = sum_i (P_i - Q_i) * ln(P_i / Q_i)

where P is the reference distribution and Q is the observed distribution over
the same fixed histogram bins. Zero-frequency bins are clipped with a small
epsilon and both vectors are renormalized before the logarithm is taken.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from lab10.src.config import (
    DRIFT_BIN_COUNT,
    DRIFT_BIN_MAX,
    DRIFT_BIN_MIN,
    INPUT_SHAPE,
    PSI_ALERT_THRESHOLD,
    PSI_EPSILON,
)

_LOG_LOCKS: dict[str, threading.Lock] = {}
_LOG_LOCKS_GUARD = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_bin_edges() -> np.ndarray:
    """Fixed histogram edges shared by the reference and every observed window."""
    return np.linspace(DRIFT_BIN_MIN, DRIFT_BIN_MAX, DRIFT_BIN_COUNT + 1, dtype=np.float64)


def append_jsonl(path: Path | str, record: dict[str, Any]) -> None:
    """Append one JSON object as a single line, serialized across threads."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    key = str(target.resolve())
    with _LOG_LOCKS_GUARD:
        lock = _LOG_LOCKS.setdefault(key, threading.Lock())
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with lock:
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def input_hash(image: np.ndarray) -> str:
    array = np.asarray(image, dtype=np.float32)
    return hashlib.sha256(array.tobytes()).hexdigest()


def histogram_proportions(values: Iterable[float], edges: np.ndarray) -> np.ndarray:
    values_array = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64)
    counts, _ = np.histogram(values_array, bins=edges)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("cannot build a histogram from an empty value set")
    return counts.astype(np.float64) / float(total)


def compute_psi(
    reference_proportions: Sequence[float],
    observed_proportions: Sequence[float],
    epsilon: float = PSI_EPSILON,
) -> float:
    """Compute PSI with zero-bin protection and renormalization."""
    expected = np.asarray(reference_proportions, dtype=np.float64)
    actual = np.asarray(observed_proportions, dtype=np.float64)
    if expected.shape != actual.shape:
        raise ValueError("reference and observed distributions must have the same shape")
    if expected.size == 0:
        raise ValueError("distributions must not be empty")
    if np.any(expected < 0) or np.any(actual < 0):
        raise ValueError("histogram proportions must be non-negative")

    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)
    expected = expected / expected.sum()
    actual = actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def image_summary(image: np.ndarray, edges: np.ndarray | None = None) -> dict[str, Any]:
    array = np.asarray(image, dtype=np.float32)
    if array.shape != INPUT_SHAPE:
        raise ValueError(f"image must have shape {INPUT_SHAPE}, got {array.shape}")
    edges = default_bin_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    counts, _ = np.histogram(array.astype(np.float64), bins=edges)
    return {
        "input_mean": float(array.mean()),
        "input_std": float(array.std()),
        "pixel_histogram_counts": [int(value) for value in counts],
        "pixel_histogram": [float(value) for value in (counts / counts.sum())],
    }


def record_request(
    log_path: Path | str,
    image: np.ndarray,
    predicted_class: int,
    confidence: float,
    latency_ms: float,
    edges: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write one successful request record without storing the raw image."""
    record = {
        "timestamp": utc_now_iso(),
        "input_hash": input_hash(image),
        "prediction": int(predicted_class),
        "confidence": float(confidence),
        "latency_ms": round(float(latency_ms), 4),
    }
    record.update(image_summary(image, edges=edges))
    append_jsonl(log_path, record)
    return record


@dataclass(frozen=True)
class DriftReference:
    bin_edges: list[float]
    proportions: list[float]
    n_images: int
    pixel_mean: float
    pixel_std: float
    source: str
    preprocessing: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "source": self.source,
            "split": "train",
            "n_images": self.n_images,
            "pixel_mean": self.pixel_mean,
            "pixel_std": self.pixel_std,
            "preprocessing": self.preprocessing,
            "bin_edges": self.bin_edges,
            "reference_proportions": self.proportions,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DriftReference":
        return cls(
            bin_edges=[float(value) for value in payload["bin_edges"]],
            proportions=[float(value) for value in payload["reference_proportions"]],
            n_images=int(payload["n_images"]),
            pixel_mean=float(payload["pixel_mean"]),
            pixel_std=float(payload["pixel_std"]),
            source=str(payload.get("source", "unknown")),
            preprocessing=str(payload.get("preprocessing", "unknown")),
            created_at=str(payload.get("created_at", "")),
        )

    @classmethod
    def load(cls, path: Path | str) -> "DriftReference":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


@dataclass
class DriftMonitor:
    """Evaluates observed image windows against a fixed reference distribution."""

    reference: DriftReference
    threshold: float = PSI_ALERT_THRESHOLD
    log_path: Path | str | None = None

    def evaluate(
        self,
        images: np.ndarray,
        window_id: str = "window",
        observed_at: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        array = np.asarray(images, dtype=np.float32)
        if array.ndim == 2:
            array = array[np.newaxis, ...]
        if array.ndim != 3 or array.shape[1:] != INPUT_SHAPE:
            raise ValueError(f"images must have shape (N, 28, 28), got {array.shape}")
        if array.shape[0] == 0:
            raise ValueError("cannot evaluate an empty window")

        edges = np.asarray(self.reference.bin_edges, dtype=np.float64)
        flat = array.reshape(-1).astype(np.float64)
        observed = histogram_proportions(flat, edges)
        psi = compute_psi(self.reference.proportions, observed)
        record = {
            "timestamp": observed_at or utc_now_iso(),
            "event": "drift_evaluation",
            "window_id": window_id,
            "n_images": int(array.shape[0]),
            "psi": round(psi, 6),
            "threshold": float(self.threshold),
            "alert": bool(psi > self.threshold),
            "input_mean": round(float(flat.mean()), 6),
            "input_std": round(float(flat.std()), 6),
            "reference_mean": self.reference.pixel_mean,
            "reference_std": self.reference.pixel_std,
            "pixel_histogram": [round(float(value), 8) for value in observed],
        }
        if persist and self.log_path is not None:
            append_jsonl(self.log_path, record)
        return record


def consecutive_alert_days(daily_alerts: Sequence[bool], required: int = 3) -> bool:
    """True when the most recent ``required`` days all carry a drift alert."""
    if required <= 0 or len(daily_alerts) < required:
        return False
    return all(daily_alerts[-required:])
