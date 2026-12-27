import io

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from heart_disease import config
from heart_disease.data import clean, load_raw
from heart_disease.features import build_preprocessor, split_xy
from sklearn.pipeline import Pipeline

RAW_SAMPLE = """63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0
67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,3.0,2
67.0,1.0,4.0,120.0,229.0,0.0,2.0,129.0,1.0,2.6,2.0,2.0,7.0,1
37.0,1.0,3.0,130.0,250.0,0.0,0.0,187.0,0.0,3.5,3.0,0.0,3.0,0
41.0,0.0,2.0,130.0,204.0,0.0,2.0,172.0,0.0,1.4,1.0,?,3.0,0
56.0,1.0,2.0,120.0,236.0,0.0,0.0,178.0,0.0,0.8,1.0,0.0,?,4
56.0,1.0,2.0,120.0,236.0,0.0,0.0,178.0,0.0,0.8,1.0,0.0,?,4
"""

SAMPLE_PATIENT = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1,
    "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
    "ca": 0, "thal": 6,
}


@pytest.fixture
def raw_df():
    return load_raw(io.StringIO(RAW_SAMPLE))


@pytest.fixture
def clean_df(raw_df):
    return clean(raw_df)


@pytest.fixture(scope="session")
def full_df():
    return pd.read_csv(config.CLEAN_FILE)


@pytest.fixture(scope="session")
def fitted_model(full_df):
    X, y = split_xy(full_df)
    model = Pipeline([("preprocess", build_preprocessor()),
                      ("clf", LogisticRegression(max_iter=1000))])
    return model.fit(X, y)
