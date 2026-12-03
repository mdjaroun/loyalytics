"""Model interpretation.

* Global: permutation importance computed on raw input columns (model agnostic).
* Local: single-feature resampling against a training background (model agnostic).
* SHAP: used automatically when the ``shap`` package is installed.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from . import config, theme  # noqa: E402

logger = logging.getLogger(__name__)


def permutation_importance_table(pipeline, X, y, n_repeats: int = 10) -> pd.DataFrame:
    """Drop in ROC-AUC when each raw column is shuffled (higher = more important)."""
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def plot_importance(table: pd.DataFrame, path=None, top: int = 12):
    """Horizontal bar chart of permutation importances."""
    top_df = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top_df["feature"], top_df["importance_mean"], xerr=top_df["importance_std"],
            color=theme.PRIMARY, ecolor="#999999")
    ax.set(xlabel="Mean drop in ROC-AUC when shuffled", title="Permutation importance (test set)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def background_sample(X_train: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    """Random sample of training customers used as the comparison population."""
    return X_train.sample(min(n, len(X_train)), random_state=config.RANDOM_STATE).reset_index(drop=True)


def local_explanation(pipeline, row: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Effect of each input on one prediction, relative to the customer population.

    For every input, its value is replaced by the values observed in ``background`` (a sample
    of training customers) and the predicted churn probabilities are averaged. The effect is
    ``p(customer) - mean p(customer with that input resampled)``: positive means the
    customer's actual value pushes the churn probability UP versus a randomly drawn customer.
    Tenure and TotalCharges are resampled together so that the profile stays coherent.
    """
    if len(row) != 1:
        raise ValueError("local_explanation expects a single-row DataFrame")
    base = float(pipeline.predict_proba(row)[0, 1])
    groups = {c: [c] for c in config.RAW_FEATURES if c not in {"tenure", "TotalCharges", "gender"}}
    groups["tenure"] = ["tenure", "TotalCharges"]

    rows = []
    for name, cols in groups.items():
        altered = pd.concat([row] * len(background), ignore_index=True)
        for c in cols:
            altered[c] = background[c].to_numpy()
        effect = base - float(pipeline.predict_proba(altered)[:, 1].mean())
        rows.append({"feature": name, "value": row.iloc[0][name], "effect": effect})
    out = pd.DataFrame(rows)
    out["abs_effect"] = out["effect"].abs()
    return out.sort_values("abs_effect", ascending=False).drop(columns="abs_effect").reset_index(drop=True)


def shap_available() -> bool:
    try:
        import shap  # noqa: F401
    except ImportError:
        return False
    return True


def shap_summary_plot(pipeline, X_background: pd.DataFrame, X_sample: pd.DataFrame, path=None):
    """SHAP summary plot for tree/linear models. Requires the optional ``shap`` package."""
    import shap

    pre = pipeline[:-1]
    model = pipeline[-1]
    background = pre.transform(X_background)
    sample = pre.transform(X_sample)
    names = list(pre[-1].get_feature_names_out())
    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sample)
    if isinstance(values, list):  # older SHAP versions return one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    shap.summary_plot(values, sample, feature_names=names, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
