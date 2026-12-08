"""Configuration and shared paths for the Lab 10 inference service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB10_ROOT = REPO_ROOT / "lab10"
SRC_DIR = LAB10_ROOT / "src"
SCRIPTS_DIR = LAB10_ROOT / "scripts"
TESTS_DIR = LAB10_ROOT / "tests"
RESULTS_DIR = LAB10_ROOT / "results"
REPORTS_DIR = LAB10_ROOT / "reports"
PLOTS_DIR = LAB10_ROOT / "plots"
LOGS_DIR = LAB10_ROOT / "logs"

DEFAULT_MODEL_PATH = REPO_ROOT / "lab07" / "checkpoints" / "baseline_teacher.pt"
DEFAULT_REQUEST_LOG = LOGS_DIR / "requests.jsonl"
DEFAULT_MONITORING_LOG = LOGS_DIR / "monitoring.jsonl"
DEFAULT_DRIFT_REFERENCE = RESULTS_DIR / "drift_reference.json"

MODEL_ID = "baseline_fp32_baselinecnn"
MODEL_ARCHITECTURE = "BaselineCNN (Lab 7 teacher, FP32)"
LAB08_REFERENCE_ACCURACY = 0.9016
REGRESSION_TOLERANCE = 0.02
REGRESSION_THRESHOLD = LAB08_REFERENCE_ACCURACY - REGRESSION_TOLERANCE
REGRESSION_SAMPLE_COUNT = 1000
REGRESSION_SAMPLE_SEED = 42

INPUT_SHAPE = (28, 28)
NORMALIZATION_MEAN = 0.2860
NORMALIZATION_STD = 0.3530

# The normalized Fashion-MNIST split occupies approximately [-0.81, 2.02].
# The serving contract allows a slightly wider, explicit range so that small
# distribution shifts remain valid requests while corrupt inputs are rejected.
INPUT_MIN = -1.0
INPUT_MAX = 3.0

DRIFT_BIN_COUNT = 40
DRIFT_BIN_MIN = -1.0
DRIFT_BIN_MAX = 3.0
PSI_ALERT_THRESHOLD = 0.2
PSI_EPSILON = 1e-6
DRIFT_CONSECUTIVE_DAYS = 3
ACCURACY_DROP_ALERT = 0.05


@dataclass(frozen=True)
class Settings:
    """Runtime settings, overridable through environment variables."""

    model_path: Path = field(default_factory=lambda: Path(os.environ.get("LAB10_MODEL_PATH", DEFAULT_MODEL_PATH)))
    request_log_path: Path = field(
        default_factory=lambda: Path(os.environ.get("LAB10_REQUEST_LOG", DEFAULT_REQUEST_LOG))
    )
    monitoring_log_path: Path = field(
        default_factory=lambda: Path(os.environ.get("LAB10_MONITORING_LOG", DEFAULT_MONITORING_LOG))
    )
    drift_reference_path: Path = field(
        default_factory=lambda: Path(os.environ.get("LAB10_DRIFT_REFERENCE", DEFAULT_DRIFT_REFERENCE))
    )
    torch_threads: int = field(default_factory=lambda: int(os.environ.get("LAB10_TORCH_THREADS", "1")))
    psi_threshold: float = PSI_ALERT_THRESHOLD

    def ensure_directories(self) -> None:
        for path in (self.request_log_path.parent, self.monitoring_log_path.parent):
            path.mkdir(parents=True, exist_ok=True)


def resolve_fashion_mnist_root(download: bool = True) -> Path:
    """Return an existing Fashion-MNIST root or a writable download location."""
    candidates = [
        REPO_ROOT / "lab03" / "data",
        REPO_ROOT / "lab10" / "data",
    ]
    for candidate in candidates:
        raw = candidate / "FashionMNIST" / "raw"
        if (raw / "t10k-images-idx3-ubyte").exists() and (raw / "train-images-idx3-ubyte").exists():
            return candidate
    fallback = REPO_ROOT / "lab10" / "data"
    fallback.mkdir(parents=True, exist_ok=True)
    if not download:
        raise FileNotFoundError(
            "Fashion-MNIST was not found. Expected lab03/data/FashionMNIST/raw or "
            "lab10/data/FashionMNIST/raw. Run the preprocessing/drift scripts with "
            "download enabled, or place the dataset in lab03/data."
        )
    return fallback
