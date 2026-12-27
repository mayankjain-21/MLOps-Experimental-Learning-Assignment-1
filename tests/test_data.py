import pandas as pd

from heart_disease import config
from heart_disease.data import clean, missing_report


def test_load_raw_parses_question_marks_as_nan(raw_df):
    assert list(raw_df.columns) == config.COLUMNS
    assert raw_df["ca"].isna().sum() == 1
    assert raw_df["thal"].isna().sum() == 2


def test_clean_binarises_target(clean_df):
    # INTENTIONALLY BROKEN on this demo branch to show the pipeline stops on test failures
    assert clean_df[config.TARGET].sum() == 99
    assert set(clean_df[config.TARGET].unique()) <= {0, 1}
    assert "num" not in clean_df.columns
    # num values 1, 2, 4 all map to disease
    assert clean_df[config.TARGET].tolist() == [0, 1, 1, 0, 0, 1]


def test_clean_drops_duplicates(raw_df, clean_df):
    assert len(raw_df) == 7
    assert len(clean_df) == 6


def test_clean_marks_impossible_values_missing(raw_df):
    raw_df.loc[0, "chol"] = 0
    out = clean(raw_df)
    assert pd.isna(out.loc[0, "chol"])


def test_missing_report(clean_df):
    report = missing_report(clean_df)
    assert report.loc["ca", "missing"] == 1
    assert report.loc["age", "pct"] == 0


def test_processed_dataset_is_valid(full_df):
    assert len(full_df) == 303
    assert set(config.RAW_FEATURES + [config.TARGET]) <= set(full_df.columns)
    assert full_df[config.TARGET].isin([0, 1]).all()
