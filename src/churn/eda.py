"""Exploratory data analysis: statistics and figures (saved to reports/figures)."""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

from . import config, data, theme  # noqa: E402

logger = logging.getLogger(__name__)

STAY, LEAVE = theme.GLOW, theme.PRIMARY
CATEGORICAL_FOR_EDA = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "gender",
]


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold"})


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate and size per category of ``column``."""
    out = df.groupby(column)[config.TARGET].agg(churn_rate="mean", customers="size").reset_index()
    return out.sort_values("churn_rate", ascending=False).reset_index(drop=True)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Cramér's V association between two categorical variables (0 = none, 1 = perfect)."""
    table = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def summary_statistics(df: pd.DataFrame) -> dict:
    """Headline numbers used in the README and the app."""
    churned = df[df[config.TARGET] == 1]
    stayed = df[df[config.TARGET] == 0]
    mw_tenure = stats.mannwhitneyu(churned["tenure"], stayed["tenure"])
    mw_monthly = stats.mannwhitneyu(churned["MonthlyCharges"], stayed["MonthlyCharges"])
    assoc = {
        c: cramers_v(df[c], df[config.TARGET])
        for c in CATEGORICAL_FOR_EDA
        if c != "SeniorCitizen"
    }
    assoc["SeniorCitizen"] = cramers_v(df["SeniorCitizen"], df[config.TARGET])
    return {
        "n_customers": int(len(df)),
        "n_churned": int(df[config.TARGET].sum()),
        "churn_rate": float(df[config.TARGET].mean()),
        "median_tenure_churned": float(churned["tenure"].median()),
        "median_tenure_stayed": float(stayed["tenure"].median()),
        "mean_monthly_churned": float(churned["MonthlyCharges"].mean()),
        "mean_monthly_stayed": float(stayed["MonthlyCharges"].mean()),
        "mannwhitney_p_tenure": float(mw_tenure.pvalue),
        "mannwhitney_p_monthly": float(mw_monthly.pvalue),
        "cramers_v_with_churn": dict(sorted(assoc.items(), key=lambda kv: -kv[1])),
        "churn_rate_by": {
            c: churn_rate_by(df, c).set_index(c)["churn_rate"].round(4).to_dict()
            for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                      "OnlineSecurity", "gender", "SeniorCitizen", "Partner", "Dependents",
                      "PaperlessBilling"]
        },
    }


def plot_target_balance(df, path=None):
    _style()
    counts = df[config.TARGET].map({0: "Stayed", 1: "Churned"}).value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(counts.index, counts.values, color=[STAY, LEAVE])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 40, f"{v:,}\n({v / counts.sum():.1%})", ha="center")
    ax.set(ylabel="Customers", title="Target distribution", ylim=(0, counts.max() * 1.18))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_numeric_distributions(df, path=None):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    labels = df[config.TARGET].map({0: "Stayed", 1: "Churned"})
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.histplot(data=df.assign(Status=labels), x=col, hue="Status", bins=30, stat="density",
                     common_norm=False, element="step", palette={"Stayed": STAY, "Churned": LEAVE},
                     ax=ax)
        ax.set_title(f"{col} by churn status")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_churn_by_categories(df, path=None):
    _style()
    cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    overall = df[config.TARGET].mean()
    for ax, col in zip(axes.ravel(), cols):
        t = churn_rate_by(df, col)
        ax.barh(t[col].astype(str), t["churn_rate"], color=LEAVE)
        ax.axvline(overall, color="black", ls="--", lw=1)
        for y, (r, n) in enumerate(zip(t["churn_rate"], t["customers"])):
            ax.text(r + 0.005, y, f"{r:.0%} (n={n:,})", va="center", fontsize=9)
        ax.set(title=f"Churn rate by {col}", xlim=(0, max(0.6, t["churn_rate"].max() + 0.15)))
        ax.invert_yaxis()
    fig.suptitle(f"Dashed line = overall churn rate ({overall:.1%})", y=1.0)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_tenure_curve(df, path=None):
    _style()
    bins = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 36, 48, 60, 72])
    t = df.groupby(bins, observed=True)[config.TARGET].agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t["tenure"].astype(str), t["mean"], "o-", color=LEAVE, lw=2)
    ax.set(xlabel="Tenure (months)", ylabel="Churn rate", title="Churn rate decreases with tenure")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_correlation_heatmap(df, path=None):
    """Pearson correlation of numeric features and one-hot key binary features with churn."""
    _style()
    num = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", config.TARGET]].copy()
    num["MonthlyContract"] = (df["Contract"] == "Month-to-month").astype(int)
    num["FiberOptic"] = (df["InternetService"] == "Fiber optic").astype(int)
    num["ElectronicCheck"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    num["NoTechSupport"] = (df["TechSupport"] == "No").astype(int)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="PuOr_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation matrix (Pearson)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_monthly_charges_by_contract(df, path=None):
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df.assign(Status=df[config.TARGET].map({0: "Stayed", 1: "Churned"})),
                x="InternetService", y="MonthlyCharges", hue="Status",
                palette={"Stayed": STAY, "Churned": LEAVE}, ax=ax)
    ax.set_title("Monthly charges by internet service and churn status")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def run_eda() -> dict:
    """Generate every EDA figure and the statistics JSON."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = data.load_clean()
    plots = {
        "eda_target_balance.png": plot_target_balance,
        "eda_numeric_distributions.png": plot_numeric_distributions,
        "eda_churn_by_categories.png": plot_churn_by_categories,
        "eda_tenure_curve.png": plot_tenure_curve,
        "eda_correlation_heatmap.png": plot_correlation_heatmap,
        "eda_monthly_charges_by_internet.png": plot_monthly_charges_by_contract,
    }
    for name, fn in plots.items():
        fig = fn(df, config.FIGURES_DIR / name)
        plt.close(fig)
    summary = summary_statistics(df)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("EDA finished: %d figures written", len(plots))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_eda()
