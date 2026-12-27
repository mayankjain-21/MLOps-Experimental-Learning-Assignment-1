import joblib
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from tests.conftest import SAMPLE_PATIENT


@pytest.fixture
def client(fitted_model, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    joblib.dump(fitted_model, path)
    monkeypatch.setattr(api_main, "MODEL_PATH", path)
    with TestClient(api_main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_prediction_and_confidence(client):
    r = client.post("/predict", json=SAMPLE_PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0.5 <= body["confidence"] <= 1
    assert "x-request-id" in r.headers


def test_predict_accepts_missing_optional_fields(client):
    payload = {k: v for k, v in SAMPLE_PATIENT.items() if k not in ("ca", "thal")}
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize("bad", [{"age": -5}, {"sex": 3}, {"chol": "high"}])
def test_predict_rejects_invalid_input(client, bad):
    assert client.post("/predict", json={**SAMPLE_PATIENT, **bad}).status_code == 422


def test_predict_rejects_missing_required_field(client):
    payload = {k: v for k, v in SAMPLE_PATIENT.items() if k != "age"}
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_predict(client):
    r = client.post("/predict/batch", json={"patients": [SAMPLE_PATIENT] * 3})
    assert r.status_code == 200 and len(r.json()) == 3


def test_metrics_exposed(client):
    client.post("/predict", json=SAMPLE_PATIENT)
    text = client.get("/metrics").text
    assert "api_requests_total" in text
    assert "model_predictions_total" in text


def test_service_unavailable_without_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api_main, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api_main.app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=SAMPLE_PATIENT).status_code == 503
