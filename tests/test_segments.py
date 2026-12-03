import pandas as pd
import pytest

from churn import segments


@pytest.fixture()
def toy():
    return pd.DataFrame(
        {
            "customerID": list("abcdef"),
            "SeniorCitizen": [0, 1, 0, 0, 1, 0],
            "Contract": ["M", "M", "M", "Y", "Y", "Y"],
            "InternetService": ["F", "F", "D", "D", "F", "D"],
            "tenure": [1, 5, 30, 60, 70, 2],
            "MonthlyCharges": [100.0, 90.0, 50.0, 30.0, 20.0, 60.0],
            "TotalCharges": [100.0, 450.0, 1500.0, 1800.0, 1400.0, 120.0],
            "Churn": [1, 1, 0, 0, 0, 1],
        }
    )


def test_churn_by_feature_counts(toy):
    r = segments.churn_by_feature(toy, "Contract").set_index("value")
    assert r.loc["M", "customers"] == 3 and r.loc["M", "churned"] == 2
    assert r.loc["M", "churn_rate"] == pytest.approx(2 / 3)


def test_unknown_column_raises(toy):
    with pytest.raises(KeyError):
        segments.churn_by_feature(toy, "nope")


def test_bands_and_senior_labels(toy):
    out = segments.add_bands(toy)
    assert out.loc[0, "TenureBand"] == "0-12 mo"
    assert out.loc[0, "ChargeBand"] == "> $90"
    assert set(out["SeniorCitizen"]) == {"No", "Yes"}


def test_top_segments_respects_min_customers(toy):
    out = segments.top_segments(toy, ("Contract", "InternetService"), min_customers=2)
    assert (out["customers"] >= 2).all()


def test_revenue_at_risk(toy):
    r = segments.revenue_at_risk(toy)
    assert r["monthly_revenue_churned"] == 250.0
    assert r["share_lost"] == pytest.approx(250 / 350)
