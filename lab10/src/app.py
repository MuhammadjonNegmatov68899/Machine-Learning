"""FastAPI inference service for Lab 10."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from lab10.src.config import Settings
from lab10.src.model import ModelArtifact, load_model_artifact
from lab10.src.monitoring import record_request
from lab10.src.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    PredictRequest,
    probabilities_are_valid,
)

LOGGER = logging.getLogger("lab10.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory so tests can isolate logging and model paths."""

    runtime_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime_settings.ensure_directories()
        torch.set_num_threads(max(1, runtime_settings.torch_threads))
        artifact = load_model_artifact(runtime_settings.model_path)
        app.state.settings = runtime_settings
        app.state.artifact = artifact
        app.state.started_at = time.perf_counter()
        LOGGER.info("Loaded model %s from %s", artifact.model_id, artifact.artifact_path)
        try:
            yield
        finally:
            app.state.artifact = None

    app = FastAPI(
        title="Lab 10 Fashion-MNIST Inference Service",
        version="1.0.0",
        description=(
            "Serves the Lab 7 BaselineCNN (FP32) on normalized 28x28 grayscale images. "
            "Returns ten softmax class probabilities."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(error.get("loc", [])), "msg": str(error.get("msg", ""))}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid request", "errors": errors},
        )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        artifact: ModelArtifact | None = getattr(request.app.state, "artifact", None)
        started_at = getattr(request.app.state, "started_at", time.perf_counter())
        return HealthResponse(
            status="ok" if artifact is not None else "degraded",
            model_loaded=artifact is not None,
            model_id=artifact.model_id if artifact is not None else None,
            architecture=artifact.architecture if artifact is not None else None,
            artifact_path=artifact.artifact_path if artifact is not None else None,
            uptime_seconds=round(time.perf_counter() - started_at, 3),
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    def predict(payload: PredictRequest, request: Request) -> PredictionResponse:
        artifact: ModelArtifact | None = getattr(request.app.state, "artifact", None)
        if artifact is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        image = np.asarray(payload.image, dtype=np.float32)
        start = time.perf_counter()
        prediction = artifact.predict(image)
        latency_ms = (time.perf_counter() - start) * 1000.0

        if not probabilities_are_valid(prediction.class_probabilities):
            raise HTTPException(status_code=500, detail="Model returned invalid probabilities")

        try:
            record_request(
                runtime_settings.request_log_path,
                image=image,
                predicted_class=prediction.predicted_class,
                confidence=prediction.confidence,
                latency_ms=latency_ms,
            )
        except OSError:
            LOGGER.exception("Failed to append request log record")

        return PredictionResponse(
            predicted_class=prediction.predicted_class,
            class_probabilities=prediction.class_probabilities,
            confidence=prediction.confidence,
            model_id=artifact.model_id,
            latency_ms=round(latency_ms, 4),
        )

    return app


app = create_app()
