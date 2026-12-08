"""API contract tests for the Lab 10 FastAPI service."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lab10.src.config import MODEL_ID
from lab10.src.schemas import probabilities_are_valid


def test_health_reports_loaded_model(api_client: TestClient):
    response = api_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_id"] == MODEL_ID
    assert body["architecture"].startswith("BaselineCNN")
    assert body["uptime_seconds"] >= 0.0


def test_health_does_not_reload_model(api_client: TestClient):
    artifact_before = api_client.app.state.artifact
    assert api_client.get("/health").status_code == 200
    assert api_client.get("/health").status_code == 200
    assert api_client.app.state.artifact is artifact_before


def test_predict_returns_ten_probabilities(api_client: TestClient, valid_payload: dict):
    response = api_client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == MODEL_ID
    assert isinstance(body["predicted_class"], int)
    assert 0 <= body["predicted_class"] <= 9
    assert len(body["class_probabilities"]) == 10
    assert probabilities_are_valid(body["class_probabilities"])
    assert body["confidence"] == pytest.approx(max(body["class_probabilities"]), abs=1e-9)
    assert body["latency_ms"] >= 0.0


def test_predict_matches_direct_model_inference(
    api_client: TestClient, valid_payload: dict, model_artifact
):
    image = np.asarray(valid_payload["image"], dtype=np.float32)
    direct = model_artifact.predict(image)
    body = api_client.post("/predict", json=valid_payload).json()
    assert body["predicted_class"] == direct.predicted_class
    assert body["confidence"] == pytest.approx(direct.confidence, abs=1e-9)


def test_predict_rejects_wrong_row_count(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"] = payload["image"][:-1]
    response = api_client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "rows" in json.dumps(response.json()["errors"])


def test_predict_rejects_wrong_column_count(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"][0] = payload["image"][0][:-1]
    response = api_client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "values" in json.dumps(response.json()["errors"])


def test_predict_rejects_ragged_rows(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"][5] = payload["image"][5][:10]
    assert api_client.post("/predict", json=payload).status_code == 400


def test_predict_rejects_nan(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"][4][4] = float("nan")
    response = api_client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "NaN" in json.dumps(response.json()["errors"])


def test_predict_rejects_infinity(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"][7][7] = float("inf")
    response = api_client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "infinity" in json.dumps(response.json()["errors"])


def test_predict_rejects_out_of_range_values(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"][0][0] = 42.0
    response = api_client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "must lie" in json.dumps(response.json()["errors"])


def test_predict_rejects_non_numeric_values(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["image"][0][0] = "not-a-number"
    assert api_client.post("/predict", json=payload).status_code == 400


def test_predict_rejects_missing_image_field(api_client: TestClient):
    response = api_client.post("/predict", json={})
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid request"


def test_predict_rejects_extra_fields(api_client: TestClient, valid_payload: dict):
    payload = copy.deepcopy(valid_payload)
    payload["unexpected"] = "value"
    assert api_client.post("/predict", json=payload).status_code == 400


def test_predict_rejects_malformed_json(api_client: TestClient):
    response = api_client.post(
        "/predict",
        content=b'{"image": [[1.0, 2.0],',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400


def test_successful_predict_writes_safe_request_log(api_client: TestClient, valid_payload: dict):
    log_path = api_client.app.state.settings.request_log_path
    response = api_client.post("/predict", json=valid_payload)
    assert response.status_code == 200

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert records
    record = records[-1]
    assert {
        "timestamp",
        "input_hash",
        "prediction",
        "confidence",
        "latency_ms",
        "input_mean",
        "input_std",
        "pixel_histogram",
    } <= set(record)
    assert len(record["input_hash"]) == 64
    assert len(record["pixel_histogram"]) == 40
    assert "image" not in record
    assert record["prediction"] == response.json()["predicted_class"]
