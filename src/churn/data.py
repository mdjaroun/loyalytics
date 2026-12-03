"""Data loading, validation, cleaning and splitting."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the input data does not match the expected schema."""


def load_raw(path: Path | str = config.DATA_RAW) -> pd.DataFrame:
    """Read the raw CSV file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(path)


def validate_schema(df: pd.DataFrame, with_target: bool = True) -> None:
    """Check that required columns exist and categorical values are known."""
    required = list(config.RAW_FEATURES) + ([config.TARGET] if with_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    for col, allowed in config.CATEGORY_VALUES.items():
        unknown = set(df[col].dropna().unique()) - set(allowed)
        if unknown:
            raise DataValidationError(f"Unexpected values in '{col}': {sorted(unknown)}")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Telco dataset.

    Steps:
      * strip whitespace in text columns
      * convert ``TotalCharges`` to numeric (11 blank strings in the raw file)
      * set ``TotalCharges`` to 0 for customers with ``tenure == 0`` (not billed yet)
      * drop exact duplicate rows and duplicated customer ids
      * encode the target as 0/1
    """
    missing = [c for c in config.RAW_FEATURES + [config.TARGET, config.ID_COLUMN]
               if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("string").str.strip().astype(object)

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    new_customers = out["tenure"] == 0
    out.loc[new_customers & out["TotalCharges"].isna(), "TotalCharges"] = 0.0
    remaining = int(out["TotalCharges"].isna().sum())
    if remaining:
        raise DataValidationError(
            f"{remaining} TotalCharges values are missing for customers with tenure > 0."
        )

    before = len(out)
    out = out.drop_duplicates().drop_duplicates(subset=config.ID_COLUMN)
    if len(out) != before:
        logger.warning("Dropped %d duplicated rows", before - len(out))

    validate_schema(out)
    if (out["tenure"] < 0).any() or (out["MonthlyCharges"] < 0).any():
        raise DataValidationError("Negative tenure or charges found.")

    out[config.TARGET] = (out[config.TARGET] == "Yes").astype(int)
    return out.reset_index(drop=True)


def load_clean(path: Path | str = config.DATA_RAW) -> pd.DataFrame:
    """Load and clean the dataset in one call."""
    return clean(load_raw(path))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned frame into model inputs and target."""
    return df[config.RAW_FEATURES].copy(), df[config.TARGET].copy()


def train_test_split_stratified(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified hold-out split. The test set is only used for final evaluation."""
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
