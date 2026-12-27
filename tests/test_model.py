import json

import joblib
import pandas as pd
import pytest

from heart_disease import config, train
from heart_disease.features import split_xy
from heart_disease.predict import predict_records
from tests.conftest import SAMPLE_PATIENT


def test_fitted_model_beats_baseline(fitted_model, full_df):
    X, y = split_xy(full_df)
    metrics = train.evaluate(fitted_model, X, y)
    assert metrics["roc_auc"] > 0.85
    assert 0 <= metrics["accuracy"] <= 1


def test_predict_records_output(fitted_model):
    out = predict_records(fitted_model, [SAMPLE_PATIENT, {**SAMPLE_PATIENT, "ca": None}])
    assert len(out) == 2
    for p in out:
        assert p["prediction"] in (0, 1)
        assert 0.5 <= p["confidence"] <= 1
        assert 0 <= p["probability_disease"] <= 1


def test_quick_training_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "MODEL_FILE", tmp_path / "model.joblib")
    monkeypatch.setattr(config, "MODEL_META_FILE", tmp_path / "model_meta.json")
    summary = train.train(quick=True, tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")

    assert summary["best_model"] in summary["comparison"]
    assert {"logistic_regression", "random_forest"} <= set(summary["comparison"])
    model = joblib.load(tmp_path / "model.joblib")
    sample = pd.DataFrame([SAMPLE_PATIENT])[config.RAW_FEATURES]
    assert model.predict_proba(sample).shape == (1, 2)
    meta = json.loads((tmp_path / "model_meta.json").read_text())
    assert meta["features"] == config.RAW_FEATURES


@pytest.mark.parametrize("quick", [True, False])
def test_candidate_grids_are_prefixed(quick):
    for _, (_, grid) in train.candidate_models(quick).items():
        assert all(k.startswith("clf__") for k in grid)
