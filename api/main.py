"""FastAPI model-serving application.

Endpoints:
    GET  /health   liveness/readiness probe
    GET  /model    model metadata
    POST /predict  single patient or batch prediction
    GET  /metrics  Prometheus metrics
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart_disease import config  # noqa: E402
from heart_disease.predict import load_metadata, predict_records  # noqa: E402

import joblib  # noqa: E402


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"ts": self.formatTime(record), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        payload.update(getattr(record, "extra_fields", {}))
        return json.dumps(payload)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("heart_api")
logger.handlers = [handler]
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
logger.propagate = False

REQUESTS = Counter("api_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Request latency", ["path"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("model_predictions_total", "Predictions by class", ["label"])
PROBABILITY = Histogram("model_prediction_probability", "Predicted disease probability",
                        buckets=[i / 10 for i in range(11)])
MODEL_LOADED = Gauge("model_loaded", "1 if the model is loaded")

MODEL_PATH = Path(os.getenv("MODEL_PATH", config.MODEL_FILE))
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = joblib.load(MODEL_PATH)
        state["meta"] = load_metadata(MODEL_PATH.with_name("model_meta.json"))
        MODEL_LOADED.set(1)
        logger.info("model loaded", extra={"extra_fields": {"path": str(MODEL_PATH)}})
    except FileNotFoundError:
        MODEL_LOADED.set(0)
        logger.error("model file not found", extra={"extra_fields": {"path": str(MODEL_PATH)}})
    yield
    state.clear()


app = FastAPI(title="Heart Disease Risk API", version="1.0.0", lifespan=lifespan)


class Patient(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1,
        "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
        "ca": 0, "thal": 6}})

    age: Annotated[float, Field(ge=1, le=120, description="Age in years")]
    sex: Annotated[int, Field(ge=0, le=1, description="1 = male, 0 = female")]
    cp: Annotated[int, Field(ge=1, le=4, description="Chest pain type (1-4)")]
    trestbps: Annotated[float, Field(gt=0, le=300, description="Resting BP (mm Hg)")]
    chol: Annotated[float, Field(gt=0, le=700, description="Serum cholesterol (mg/dl)")]
    fbs: Annotated[int, Field(ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")]
    restecg: Annotated[int, Field(ge=0, le=2, description="Resting ECG result (0-2)")]
    thalach: Annotated[float, Field(gt=0, le=250, description="Max heart rate achieved")]
    exang: Annotated[int, Field(ge=0, le=1, description="Exercise-induced angina")]
    oldpeak: Annotated[float, Field(ge=-5, le=10, description="ST depression")]
    slope: Annotated[int, Field(ge=1, le=3, description="Slope of peak ST segment")]
    ca: Annotated[int | None, Field(default=None, ge=0, le=3,
                                    description="Major vessels coloured (0-3)")]
    thal: Annotated[int | None, Field(default=None, description="3 normal, 6 fixed, 7 reversible")]


class BatchRequest(BaseModel):
    patients: list[Patient] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    prediction: int
    label: str
    probability_disease: float
    confidence: float


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed = time.perf_counter() - start
        path = request.url.path
        REQUESTS.labels(request.method, path, str(status)).inc()
        LATENCY.labels(path).observe(elapsed)
        if path != "/metrics":
            logger.info("request", extra={"extra_fields": {
                "request_id": request_id, "method": request.method, "path": path,
                "status": status, "latency_ms": round(elapsed * 1000, 2),
                "client": request.client.host if request.client else None}})


def _require_model():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return state["model"]


def _record(preds: list[dict]) -> None:
    for p in preds:
        PREDICTIONS.labels(p["label"]).inc()
        PROBABILITY.observe(p["probability_disease"])


@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "degraded",
            "model_loaded": "model" in state}


@app.get("/model")
def model_info():
    _require_model()
    meta = state.get("meta", {})
    return {k: meta.get(k) for k in ("best_model", "trained_at", "run_id", "params", "features")}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    model = _require_model()
    result = predict_records(model, [patient.model_dump()])[0]
    _record([result])
    logger.info("prediction", extra={"extra_fields": {"input": patient.model_dump(), **result}})
    return result


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: BatchRequest):
    model = _require_model()
    results = predict_records(model, [p.model_dump() for p in batch.patients])
    _record(results)
    return results


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
