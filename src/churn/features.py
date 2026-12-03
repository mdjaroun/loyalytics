"""Feature engineering and preprocessing pipeline.

All transformations live inside scikit-learn estimators, so they are fitted on the
training folds only (no data leakage) and the saved model accepts raw customer rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "n_addon_services",
    "n_protection_services",
    "n_streaming_services",
    "avg_monthly_billed",
    "charge_ratio",
    "SeniorCitizen",
    "has_internet",
    "auto_pay",
    "monthly_contract",
    "has_family",
]
CATEGORICAL_FEATURES = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_bucket",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain features from raw customer columns.

    The transformer is stateless (row-wise), hence leak-free by construction.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        missing = [c for c in config.RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        df = X.copy()
        yes = lambda cols: (df[cols] == "Yes").sum(axis=1)  # noqa: E731

        df["n_addon_services"] = yes(config.ADDON_SERVICES)
        df["n_protection_services"] = yes(config.PROTECTION_SERVICES)
        df["n_streaming_services"] = yes(config.STREAMING_SERVICES)
        df["has_internet"] = (df["InternetService"] != "No").astype(int)
        df["auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
        df["monthly_contract"] = (df["Contract"] == "Month-to-month").astype(int)
        df["has_family"] = ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).astype(int)

        tenure = df["tenure"].astype(float)
        billed = df["TotalCharges"].astype(float)
        avg = np.where(tenure > 0, billed / tenure.where(tenure > 0, 1.0), df["MonthlyCharges"])
        df["avg_monthly_billed"] = avg
        df["charge_ratio"] = df["MonthlyCharges"] / np.where(avg > 0, avg, 1.0)

        df["tenure_bucket"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, np.inf],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(str)
        return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical ones."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(estimator) -> Pipeline:
    """Full pipeline: feature engineering -> preprocessing -> classifier."""
    return Pipeline(
        [
            ("features", FeatureEngineer()),
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )
