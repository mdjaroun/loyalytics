"""Metrics, threshold selection and evaluation plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config, theme  # noqa: E402

PALETTE = theme.MODEL_PALETTE


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Classification metrics at a given probability threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def best_f1_threshold(y_true, y_proba) -> float:
    """Threshold maximising F1. Must be computed on training/out-of-fold data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def expected_net_benefit(y_true, y_proba, threshold: float, assumptions: dict | None = None) -> float:
    """Expected net value of contacting every customer scored at/above ``threshold``.

    Uses the illustrative assumptions in ``config.BUSINESS_ASSUMPTIONS``: contacting costs
    money, and a successful retention of a true churner preserves its lifetime value.
    """
    a = assumptions or config.BUSINESS_ASSUMPTIONS
    y_true = np.asarray(y_true)
    contacted = np.asarray(y_proba) >= threshold
    true_churners_contacted = int((contacted & (y_true == 1)).sum())
    gain = true_churners_contacted * a["retention_success_rate"] * a["customer_lifetime_value"]
    cost = int(contacted.sum()) * a["retention_offer_cost"]
    return float(gain - cost)


def cost_based_threshold(y_true, y_proba, assumptions: dict | None = None) -> float:
    """Threshold maximising the expected net benefit (computed on out-of-fold data)."""
    grid = np.linspace(0.05, 0.95, 91)
    values = [expected_net_benefit(y_true, y_proba, t, assumptions) for t in grid]
    return float(grid[int(np.argmax(values))])


def risk_band_table(y_true, y_proba) -> pd.DataFrame:
    """Observed churn rate per risk band, to check that the bands are meaningful."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    rows = []
    for low, high, label in config.RISK_BANDS:
        mask = (y_proba >= low) & (y_proba < high)
        n = int(mask.sum())
        rows.append(
            {
                "band": label,
                "customers": n,
                "share_of_customers": n / len(y_true),
                "observed_churn_rate": float(y_true[mask].mean()) if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def risk_level(probability: float) -> str:
    """Map a probability to Low / Medium / High."""
    for low, high, label in config.RISK_BANDS:
        if low <= probability < high:
            return label
    raise ValueError(f"Probability out of range: {probability}")


def _style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titleweight": "bold",
        }
    )


def plot_roc_curves(y_true, probas: dict, path=None):
    """ROC curves for several models on the same axes."""
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for color, (name, proba) in zip(PALETTE, probas.items()):
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_confusion_matrices(y_true, probas: dict, thresholds: dict, path=None):
    """One confusion matrix per model at its own decision threshold."""
    _style()
    n = len(probas)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, (name, proba) in zip(axes.ravel(), probas.items()):
        thr = thresholds[name]
        cm = confusion_matrix(y_true, (np.asarray(proba) >= thr).astype(int))
        ax.imshow(cm, cmap=theme.SEQUENTIAL)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Stay", "Churn"],
               yticklabels=["Stay", "Churn"], xlabel="Predicted", ylabel="Actual",
               title=f"{name}\n(threshold {thr:.2f})")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_calibration(y_true, probas: dict, path=None, bins: int = 10):
    """Reliability diagram: predicted probability vs observed churn rate."""
    from sklearn.calibration import calibration_curve

    _style()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for color, (name, proba) in zip(PALETTE, probas.items()):
        frac, mean_pred = calibration_curve(y_true, proba, n_bins=bins, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", color=color, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfectly calibrated")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed churn rate",
           title="Calibration (test set)")
    ax.legend(frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
