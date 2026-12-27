"""Feature engineering and the reusable preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from heart_disease import config


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add domain-motivated features.

    * ``hr_reserve_ratio`` - achieved max heart rate relative to the
      age-predicted maximum (220 - age). Low values indicate chronotropic
      incompetence, a known cardiac risk marker.
    * ``chol_age_ratio`` - cholesterol normalised by age.
    """
    X = X.copy()
    age = pd.to_numeric(X["age"], errors="coerce")
    X["hr_reserve_ratio"] = pd.to_numeric(X["thalach"], errors="coerce") / (220 - age)
    X["chol_age_ratio"] = pd.to_numeric(X["chol"], errors="coerce") / age
    return X.replace([np.inf, -np.inf], np.nan)


def build_preprocessor() -> Pipeline:
    """Feature engineering + ColumnTransformer (impute / scale / one-hot)."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    binary = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES),
        ("bin", binary, config.BINARY_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("engineer", FunctionTransformer(add_engineered_features, validate=False)),
        ("columns", columns),
    ])


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[config.RAW_FEATURES].astype(float)
    y = df[config.TARGET].astype(int)
    return X, y
