import pytest

from churn import config, explain, predict
from churn.data import DataValidationError

pytestmark = pytest.mark.skipif(
    not (config.MODEL_PATH.exists() and config.METADATA_PATH.exists()),
    reason="Trained model not found: run `python -m churn.train` first.",
)


@pytest.fixture(scope="module")
def artifacts():
    return predict.load_artifacts()


def test_risky_customer_scores_higher_than_loyal_one(artifacts, sample_customer):
    pipe, meta = artifacts
    risky = predict.predict_churn(pipe, sample_customer, meta["threshold"])
    loyal = dict(sample_customer, Contract="Two year", tenure=60, PaymentMethod="Credit card (automatic)",
                 TechSupport="Yes", OnlineSecurity="Yes", MonthlyCharges=60.0)
    safe = predict.predict_churn(pipe, loyal, meta["threshold"])
    assert 0 <= safe["probability"] < risky["probability"] <= 1
    assert risky["risk_level"] == "High" and safe["risk_level"] == "Low"
    assert risky["will_churn"] and not safe["will_churn"]


def test_invalid_inputs_rejected(artifacts, sample_customer):
    with pytest.raises(DataValidationError):
        predict.predict_churn(artifacts[0], dict(sample_customer, Contract="Lifetime"))
    with pytest.raises(DataValidationError):
        predict.predict_churn(artifacts[0], dict(sample_customer, MonthlyCharges=-5))
    bad = dict(sample_customer)
    del bad["Contract"]
    with pytest.raises(DataValidationError):
        predict.predict_churn(artifacts[0], bad)


def test_local_explanation_structure(artifacts, sample_customer):
    pipe, meta = artifacts
    frame = predict.build_customer_frame(sample_customer)
    eff = explain.local_explanation(pipe, frame, predict.background_frame(meta))
    assert {"feature", "value", "effect"} <= set(eff.columns)
    assert "gender" not in set(eff["feature"])
    by_feature = eff.set_index("feature")["effect"]
    # Month-to-month contract and very short tenure must be flagged as risk-increasing.
    assert by_feature["Contract"] > 0.05
    assert by_feature["tenure"] > 0.05


def test_model_is_reproducible(artifacts, sample_customer):
    pipe, _ = artifacts
    frame = predict.build_customer_frame(sample_customer)
    assert pipe.predict_proba(frame)[0, 1] == pipe.predict_proba(frame)[0, 1]


def test_missing_model_raises(tmp_path):
    with pytest.raises(predict.ModelNotFoundError):
        predict.load_artifacts(tmp_path / "x.joblib", tmp_path / "x.json")


def test_metadata_contents(artifacts):
    _, meta = artifacts
    assert 0 < meta["threshold"] < 1
    assert meta["test_metrics_at_threshold"]["roc_auc"] > 0.80
