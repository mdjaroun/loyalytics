import numpy as np
import pytest

from churn import config, evaluate, recommend
from churn.train import select_best


def test_compute_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    m = evaluate.compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["accuracy"] == m["precision"] == m["recall"] == m["f1"] == m["roc_auc"] == 1.0


def test_best_f1_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    thr = evaluate.best_f1_threshold(y, p)
    assert 0.3 < thr <= 0.6


def test_risk_levels_cover_range():
    assert evaluate.risk_level(0.0) == "Low"
    assert evaluate.risk_level(0.45) == "Medium"
    assert evaluate.risk_level(1.0) == "High"
    with pytest.raises(ValueError):
        evaluate.risk_level(-0.1)


def test_risk_band_table_counts():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.4, 0.7, 0.9])
    t = evaluate.risk_band_table(y, p)
    assert t["customers"].sum() == 5
    assert t.set_index("band").loc["High", "observed_churn_rate"] == 1.0


def test_net_benefit_arithmetic():
    a = {"retention_offer_cost": 10.0, "customer_lifetime_value": 100.0, "retention_success_rate": 0.5}
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    # contacts 3 customers (2 churners): gain 2*0.5*100 = 100, cost 3*10 = 30
    assert evaluate.expected_net_benefit(y, p, 0.5, a) == pytest.approx(70.0)


def test_select_best_prefers_simple_model_within_tolerance():
    scores = {"Logistic Regression": 0.846, "Random Forest": 0.847, "HistGradientBoosting": 0.8485}
    assert select_best(scores) == "Random Forest"
    assert select_best({"Logistic Regression": 0.84, "HistGradientBoosting": 0.86}) == "HistGradientBoosting"


def test_recommendations_for_risky_customer(sample_customer):
    actions = recommend.recommend(sample_customer, "High")
    titles = [a["action"] for a in actions]
    assert titles[0].startswith("Escalate")
    assert any("contract" in t.lower() for t in titles)
    assert any("automatic payment" in t.lower() for t in titles)


def test_recommendations_for_safe_customer(sample_customer):
    sample_customer.update({"Contract": "Two year", "tenure": 60, "InternetService": "No",
                            "OnlineSecurity": "No internet service", "TechSupport": "No internet service",
                            "OnlineBackup": "No internet service", "DeviceProtection": "No internet service",
                            "StreamingTV": "No internet service", "StreamingMovies": "No internet service",
                            "PaymentMethod": "Credit card (automatic)", "Partner": "Yes",
                            "PaperlessBilling": "No", "MonthlyCharges": 25.0})
    actions = recommend.recommend(sample_customer, "Low")
    assert len(actions) >= 1 and len(actions) <= 2
    assert config.RISK_BANDS[0][2] == "Low"
