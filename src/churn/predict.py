"""Inference helpers used by the Streamlit app and by tests."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from . import config
from .data import DataValidationError, validate_schema
from .evaluate import risk_level


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model artifacts are missing."""


def load_artifacts(
    model_path: Path | str = config.MODEL_PATH,
    metadata_path: Path | str = config.METADATA_PATH,
):
    """Load the trained pipeline and its metadata."""
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    if not model_path.exists() or not metadata_path.exists():
        raise ModelNotFoundError(
            "Trained model not found. Run `python -m churn.train` to create it."
        )
    pipeline = joblib.load(model_path)
    with open(metadata_path, encoding="utf-8") as fh:
        metadata = json.load(fh)
    return pipeline, metadata


def build_customer_frame(customer: dict) -> pd.DataFrame:
    """Turn a dict of customer attributes into a validated one-row DataFrame.

    ``TotalCharges`` is estimated as ``tenure * MonthlyCharges`` when not provided.
    """
    data = dict(customer)
    data.setdefault("gender", "Female")
    if "TotalCharges" not in data or data["TotalCharges"] is None:
        data["TotalCharges"] = float(data["tenure"]) * float(data["MonthlyCharges"])
    frame = pd.DataFrame([data])
    missing = [c for c in config.RAW_FEATURES if c not in frame.columns]
    if missing:
        raise DataValidationError(f"Missing customer fields: {missing}")
    frame = frame[config.RAW_FEATURES]
    if (frame[["tenure", "MonthlyCharges", "TotalCharges"]] < 0).any().any():
        raise DataValidationError("tenure and charges must be non-negative.")
    validate_schema(frame, with_target=False)
    return frame


def predict_churn(pipeline, customer: dict, threshold: float = 0.5) -> dict:
    """Return churn probability, risk level and binary decision for one customer."""
    frame = build_customer_frame(customer)
    probability = float(pipeline.predict_proba(frame)[0, 1])
    return {
        "probability": probability,
        "risk_level": risk_level(min(probability, 1.0)),
        "will_churn": bool(probability >= threshold),
        "frame": frame,
    }


def background_frame(metadata: dict) -> pd.DataFrame:
    """Background customers stored in the model metadata (for local explanations)."""
    return pd.DataFrame(metadata["background"])[config.RAW_FEATURES]
