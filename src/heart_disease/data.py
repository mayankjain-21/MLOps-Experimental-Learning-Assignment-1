"""Data acquisition and cleaning for the UCI Heart Disease (Cleveland) dataset."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from heart_disease import config

logger = logging.getLogger(__name__)


def download_raw(url: str = config.UCI_URL, dest: Path = config.RAW_FILE,
                 force: bool = False) -> Path:
    """Download the raw Cleveland file from UCI (skipped if already present)."""
    dest = Path(dest)
    if dest.exists() and not force:
        logger.info("Raw data already present at %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Read the headerless raw file; '?' marks missing values."""
    return pd.read_csv(path, header=None, names=config.COLUMNS, na_values="?")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw data.

    * coerces every column to numeric,
    * drops exact duplicate rows,
    * binarises the target (num 0 -> 0 = no disease, 1-4 -> 1 = disease),
    * casts discrete columns to nullable ints.

    Missing values (only in ``ca`` and ``thal``) are intentionally kept so the
    imputers inside the model pipeline learn them from training data only,
    avoiding train/test leakage and making inference robust to missing input.
    """
    df = df.copy()
    df = df.apply(pd.to_numeric, errors="coerce")
    before = len(df)
    df = df.drop_duplicates()
    if len(df) != before:
        logger.info("Dropped %d duplicate rows", before - len(df))

    df = df[df["num"].notna()]
    df[config.TARGET] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])

    discrete = config.BINARY_FEATURES + config.CATEGORICAL_FEATURES + ["ca"]
    for col in discrete:
        df[col] = df[col].round().astype("Int64")

    # Physiologically impossible values become missing so they are imputed.
    for col in ("trestbps", "chol"):
        df.loc[df[col] <= 0, col] = np.nan
    return df.reset_index(drop=True)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    return pd.DataFrame({"missing": counts, "pct": (counts / len(df) * 100).round(2)})


def load_clean(path: Path = config.CLEAN_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_dataset(force_download: bool = False) -> pd.DataFrame:
    """Download (if needed), clean and persist the dataset; return clean frame."""
    raw_path = download_raw(force=force_download)
    df = clean(load_raw(raw_path))
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_FILE, index=False)
    logger.info("Saved clean dataset (%d rows) to %s", len(df), config.CLEAN_FILE)
    return df
