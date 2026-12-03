"""Segment analysis on the real customer base (no modelling, only counting).

Everything here is a plain group-by on the cleaned dataset, so every figure can be
re-derived by hand from the CSV.
"""

from __future__ import annotations

import itertools

import pandas as pd

from churn import config

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]
CHARGE_BINS = [0, 35, 70, 90, 200]
CHARGE_LABELS = ["< $35", "$35-70", "$70-90", "> $90"]


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with human-readable tenure and monthly-charge bands."""
    out = df.copy()
    out["TenureBand"] = pd.cut(out["tenure"], TENURE_BINS, labels=TENURE_LABELS)
    out["ChargeBand"] = pd.cut(out["MonthlyCharges"], CHARGE_BINS, labels=CHARGE_LABELS)
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return out


def categorical_features(df: pd.DataFrame) -> list[str]:
    skip = {config.ID_COLUMN, config.TARGET, "tenure", "MonthlyCharges", "TotalCharges"}
    return [c for c in df.columns if c not in skip and df[c].nunique() <= 6]


def churn_by_feature(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churners and churn rate for every value of ``column``."""
    if column not in df.columns:
        raise KeyError(column)
    grouped = df.groupby(column, observed=True)[config.TARGET].agg(customers="size", churned="sum")
    grouped["churn_rate"] = grouped["churned"] / grouped["customers"]
    return grouped.reset_index().rename(columns={column: "value"})


def top_segments(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("Contract", "InternetService", "TenureBand", "PaymentMethod"),
    min_customers: int = 100,
    pair_size: int = 2,
    top: int = 10,
) -> pd.DataFrame:
    """Two-feature segments with at least ``min_customers`` customers, by churn rate."""
    rows = []
    for a, b in itertools.combinations(columns, pair_size):
        g = df.groupby([a, b], observed=True)[config.TARGET].agg(customers="size", churned="sum")
        g = g[g["customers"] >= min_customers].reset_index()
        for _, r in g.iterrows():
            rows.append(
                {
                    "segment": f"{a}={r[a]} & {b}={r[b]}",
                    "customers": int(r["customers"]),
                    "churned": int(r["churned"]),
                    "churn_rate": float(r["churned"] / r["customers"]),
                }
            )
    return pd.DataFrame(rows).sort_values("churn_rate", ascending=False).head(top).reset_index(drop=True)


def revenue_at_risk(df: pd.DataFrame) -> dict[str, float]:
    """Monthly recurring revenue of customers who left, versus the whole base."""
    total = float(df["MonthlyCharges"].sum())
    lost = float(df.loc[df[config.TARGET] == 1, "MonthlyCharges"].sum())
    return {"monthly_revenue_total": total, "monthly_revenue_churned": lost, "share_lost": lost / total}
