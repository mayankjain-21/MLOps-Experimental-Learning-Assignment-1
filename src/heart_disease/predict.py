"""Inference helpers shared by the API and batch scripts."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from heart_disease import config


@lru_cache(maxsize=1)
def load_model(path: str | Path = config.MODEL_FILE):
    return joblib.load(path)


def load_metadata(path: Path = config.MODEL_META_FILE) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def predict_records(model, records: list[dict]) -> list[dict]:
    """Predict for a list of raw-feature dicts; returns label + probabilities."""
    X = pd.DataFrame(records, columns=config.RAW_FEATURES).astype(float)
    proba = model.predict_proba(X)[:, 1]
    out = []
    for p in proba:
        label = int(p >= 0.5)
        out.append({
            "prediction": label,
            "label": "heart disease" if label else "no heart disease",
            "probability_disease": round(float(p), 4),
            "confidence": round(float(p if label else 1 - p), 4),
        })
    return out
