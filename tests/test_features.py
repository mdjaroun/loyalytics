import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from churn import config, data, features


def test_feature_engineer_output_columns(clean_df):
    X, _ = data.split_xy(clean_df)
    out = features.FeatureEngineer().fit_transform(X)
    assert list(out.columns) == features.NUMERIC_FEATURES + features.CATEGORICAL_FEATURES
    assert len(out) == len(X)
    assert not out[features.NUMERIC_FEATURES].isna().any().any()
    assert "gender" not in out.columns


def test_engineered_values(sample_customer):
    from churn.predict import build_customer_frame

    sample_customer.update({"OnlineSecurity": "Yes", "TechSupport": "Yes", "StreamingTV": "Yes",
                            "Partner": "Yes", "PaymentMethod": "Credit card (automatic)"})
    out = features.FeatureEngineer().fit_transform(build_customer_frame(sample_customer)).iloc[0]
    assert out["n_addon_services"] == 3
    assert out["n_protection_services"] == 2
    assert out["n_streaming_services"] == 1
    assert out["auto_pay"] == 1 and out["monthly_contract"] == 1 and out["has_family"] == 1
    assert out["tenure_bucket"] == "0-12m"


def test_zero_tenure_does_not_divide_by_zero(sample_customer):
    from churn.predict import build_customer_frame

    sample_customer["tenure"] = 0
    out = features.FeatureEngineer().fit_transform(build_customer_frame(sample_customer)).iloc[0]
    assert np.isfinite(out["avg_monthly_billed"]) and np.isfinite(out["charge_ratio"])


def test_missing_columns_raise(clean_df):
    X, _ = data.split_xy(clean_df)
    with pytest.raises(ValueError):
        features.FeatureEngineer().fit_transform(X.drop(columns=["Contract"]))


def test_pipeline_has_no_leakage(clean_df):
    """Scaler statistics must come from the training rows only."""
    X, y = data.split_xy(clean_df)
    X_tr, X_te, y_tr, _ = data.train_test_split_stratified(X, y)
    pipe = features.build_pipeline(LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"]
    train_mean = features.FeatureEngineer().fit_transform(X_tr)["tenure"].mean()
    full_mean = features.FeatureEngineer().fit_transform(X)["tenure"].mean()
    idx = features.NUMERIC_FEATURES.index("tenure")
    assert scaler.mean_[idx] == pytest.approx(train_mean)
    assert scaler.mean_[idx] != pytest.approx(full_mean, abs=1e-9)


def test_pipeline_handles_unseen_category(clean_df, sample_customer):
    from churn.predict import build_customer_frame

    X, y = data.split_xy(clean_df)
    pipe = features.build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    frame = build_customer_frame(sample_customer)
    frame["PaymentMethod"] = "Crypto"  # bypasses validation on purpose
    proba = pipe.predict_proba(frame)[0, 1]
    assert 0 <= proba <= 1
