"""Locust scenario for the Lab 10 FastAPI inference service."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from locust import HttpUser, between, task

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_payloads() -> list[dict]:
    payload_path = os.environ.get("LAB10_LOCUST_PAYLOADS")
    if payload_path and Path(payload_path).exists():
        with Path(payload_path).open("r", encoding="utf-8") as handle:
            return json.load(handle)

    from lab10.src.data import load_fmnist_split

    images, _ = load_fmnist_split(train=False, indices=list(range(20)), batch_size=20)
    return [{"image": image.astype(np.float32).tolist()} for image in images]


PAYLOADS = _build_payloads()


class PredictUser(HttpUser):
    """Continuously calls POST /predict with a deterministic set of test images."""

    wait_time = between(0.01, 0.05)

    @task
    def predict(self) -> None:
        with self.client.post("/predict", json=random.choice(PAYLOADS), catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")
                return
            body = response.json()
            probabilities = body.get("class_probabilities", [])
            if len(probabilities) != 10:
                response.failure(f"expected 10 probabilities, got {len(probabilities)}")
            elif abs(sum(probabilities) - 1.0) > 1e-4:
                response.failure(f"probabilities do not sum to 1: {sum(probabilities)}")
