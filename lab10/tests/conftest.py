"""Shared pytest fixtures for the Lab 10 test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab10.src.app import create_app  # noqa: E402
from lab10.src.config import DEFAULT_MODEL_PATH, Settings  # noqa: E402
from lab10.src.data import load_fmnist_split  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def lab10_root(repo_root: Path) -> Path:
    return repo_root / "lab10"


@pytest.fixture(scope="session")
def api_client(tmp_path_factory: pytest.TempPathFactory):
    log_dir = tmp_path_factory.mktemp("lab10-api-logs")
    settings = Settings(
        model_path=DEFAULT_MODEL_PATH,
        request_log_path=log_dir / "requests.jsonl",
        monitoring_log_path=log_dir / "monitoring.jsonl",
        drift_reference_path=log_dir / "drift_reference.json",
        torch_threads=2,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def model_artifact(api_client: TestClient):
    return api_client.app.state.artifact


@pytest.fixture(scope="session")
def sample_images() -> tuple[np.ndarray, np.ndarray]:
    return load_fmnist_split(train=False, indices=list(range(10)), batch_size=10)


@pytest.fixture(scope="session")
def valid_payload(sample_images) -> dict:
    images, _ = sample_images
    return {"image": images[0].astype(np.float32).tolist()}
