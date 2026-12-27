import numpy as np
import pandas as pd
import pytest

from heart_disease.features import add_engineered_features, build_preprocessor, split_xy


def test_engineered_features_values():
    X = pd.DataFrame({"age": [60.0], "thalach": [80.0], "chol": [240.0]})
    out = add_engineered_features(X)
    assert out.loc[0, "hr_reserve_ratio"] == pytest.approx(0.5)
    assert out.loc[0, "chol_age_ratio"] == pytest.approx(4.0)
    assert "hr_reserve_ratio" not in X.columns  # input not mutated


def test_engineered_features_handle_division_by_zero():
    X = pd.DataFrame({"age": [220.0], "thalach": [100.0], "chol": [200.0]})
    assert np.isnan(add_engineered_features(X).loc[0, "hr_reserve_ratio"])


def test_preprocessor_imputes_scales_and_encodes(clean_df):
    X, _ = split_xy(clean_df)
    Xt = build_preprocessor().fit_transform(X)
    assert not np.isnan(Xt).any()
    # 8 numeric (6 + 2 engineered) + 3 binary + one-hot columns
    assert Xt.shape[0] == len(X) and Xt.shape[1] > 11


def test_preprocessor_handles_unseen_category(full_df):
    X, _ = split_xy(full_df)
    pre = build_preprocessor().fit(X)
    row = X.iloc[[0]].copy()
    row["cp"] = 99
    row["ca"] = np.nan
    assert not np.isnan(pre.transform(row)).any()
