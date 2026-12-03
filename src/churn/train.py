"""Training entry point: `python -m churn.train`.

Protocol (leak-free):
  1. Stratified train/test split; the test set is touched once, at the very end.
  2. Every model is tuned with RandomizedSearchCV (stratified 5-fold, ROC-AUC) on the
     training set only. All preprocessing is inside the pipeline, so it is refit per fold.
  3. The model is selected on cross-validated ROC-AUC (not on test results). Among models
     within ``SELECTION_TOLERANCE`` of the best, the simplest one is preferred.
  4. The decision threshold is chosen on out-of-fold training predictions.
  5. Final metrics are computed once on the held-out test set.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict  # noqa: E402

from . import config, data, eda, evaluate, explain, features  # noqa: E402

logger = logging.getLogger("churn.train")

SELECTION_TOLERANCE = 0.002
SIMPLICITY_ORDER = {  # lower = simpler / more interpretable
    "Logistic Regression": 0,
    "Logistic Regression (no class weights)": 0,
    "Random Forest": 1,
    "HistGradientBoosting": 2,
    "XGBoost": 2,
}


def get_candidates(n_pos: int, n_neg: int, random_state: int = config.RANDOM_STATE) -> dict:
    """Return {name: (estimator, param_distributions)}.

    Class imbalance (~27% churners) is handled with class weights inside each model, which
    is applied on training folds only. XGBoost is included when the package is installed.
    """
    candidates = {
        "Logistic Regression (no class weights)": (
            LogisticRegression(max_iter=3000, random_state=random_state),
            {"model__C": loguniform(1e-3, 1e2)},
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state),
            {"model__C": loguniform(1e-3, 1e2)},
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample", n_jobs=1, random_state=random_state
            ),
            {
                "model__n_estimators": randint(150, 400),
                "model__max_depth": randint(4, 14),
                "model__min_samples_leaf": randint(3, 25),
                "model__max_features": uniform(0.2, 0.6),
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced", early_stopping=True, random_state=random_state
            ),
            {
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__max_depth": randint(2, 6),
                "model__max_leaf_nodes": randint(8, 32),
                "model__min_samples_leaf": randint(20, 80),
                "model__l2_regularization": loguniform(1e-3, 10),
            },
        ),
    }
    try:
        from xgboost import XGBClassifier

        candidates["XGBoost"] = (
            XGBClassifier(
                eval_metric="logloss",
                scale_pos_weight=n_neg / n_pos,
                n_jobs=1,
                random_state=random_state,
                tree_method="hist",
            ),
            {
                "model__n_estimators": randint(150, 500),
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__max_depth": randint(2, 6),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__min_child_weight": randint(1, 10),
                "model__reg_lambda": loguniform(1e-2, 10),
            },
        )
    except ImportError:
        logger.warning("xgboost is not installed: XGBoost is skipped in this run.")
    return candidates


def select_best(cv_scores: dict[str, float]) -> str:
    """Highest CV AUC; within the tolerance, prefer the simplest model."""
    best = max(cv_scores.values())
    close = [n for n, s in cv_scores.items() if best - s <= SELECTION_TOLERANCE]
    return sorted(close, key=lambda n: (SIMPLICITY_ORDER.get(n, 9), -cv_scores[n]))[0]


def run(n_iter: int = 25, quick: bool = False) -> dict:
    """Run the full training protocol and write all artifacts."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = data.load_clean()
    X, y = data.split_xy(df)
    X_train, X_test, y_train, y_test = data.train_test_split_stratified(X, y)
    logger.info("Train %s | Test %s | churn rate train %.3f test %.3f",
                X_train.shape, X_test.shape, y_train.mean(), y_test.mean())

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    candidates = get_candidates(int(y_train.sum()), int((1 - y_train).sum()))
    n_jobs = 1 if quick else -1

    fitted, oof, test_proba, cv_auc, best_params = {}, {}, {}, {}, {}
    for name, (estimator, space) in candidates.items():
        logger.info("Tuning %s ...", name)
        search = RandomizedSearchCV(
            features.build_pipeline(estimator),
            space,
            n_iter=min(n_iter, 4) if quick else n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=config.RANDOM_STATE,
            n_jobs=n_jobs,
            refit=True,
        )
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        cv_auc[name] = float(search.best_score_)
        best_params[name] = {k.replace("model__", ""): _py(v) for k, v in search.best_params_.items()}
        oof[name] = cross_val_predict(
            search.best_estimator_, X_train, y_train, cv=cv, method="predict_proba", n_jobs=n_jobs
        )[:, 1]
        test_proba[name] = fitted[name].predict_proba(X_test)[:, 1]
        logger.info("  CV AUC %.4f | params %s", cv_auc[name], best_params[name])

    # Thresholds are chosen on out-of-fold TRAIN predictions only.
    thr_f1 = {n: evaluate.best_f1_threshold(y_train, oof[n]) for n in fitted}
    thr_cost = {n: evaluate.cost_based_threshold(y_train, oof[n]) for n in fitted}

    rows = []
    for name in fitted:
        at_default = evaluate.compute_metrics(y_test, test_proba[name], 0.5)
        at_tuned = evaluate.compute_metrics(y_test, test_proba[name], thr_f1[name])
        rows.append({
            "model": name,
            "cv_roc_auc": cv_auc[name],
            "test_roc_auc": at_default["roc_auc"],
            "test_brier": at_default["brier"],
            "threshold_f1": thr_f1[name],
            "accuracy": at_tuned["accuracy"],
            "precision": at_tuned["precision"],
            "recall": at_tuned["recall"],
            "f1": at_tuned["f1"],
            "accuracy@0.5": at_default["accuracy"],
            "precision@0.5": at_default["precision"],
            "recall@0.5": at_default["recall"],
            "f1@0.5": at_default["f1"],
        })
    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    best_name = select_best(cv_auc)
    best_model = fitted[best_name]
    threshold = thr_f1[best_name]
    logger.info("Selected model: %s (threshold %.3f)", best_name, threshold)

    # Figures: compare models on the test set (the no-class-weight LR is an ablation only).
    shown = [n for n in fitted if n != "Logistic Regression (no class weights)"]
    plots = {n: test_proba[n] for n in shown}
    plt.close(evaluate.plot_roc_curves(y_test, plots, config.FIGURES_DIR / "roc_curves.png"))
    plt.close(evaluate.plot_confusion_matrices(
        y_test, plots, {n: thr_f1[n] for n in shown}, config.FIGURES_DIR / "confusion_matrices.png"))
    plt.close(evaluate.plot_calibration(y_test, plots, config.FIGURES_DIR / "calibration.png"))

    importance = explain.permutation_importance_table(best_model, X_test, y_test)
    importance.to_csv(config.REPORTS_DIR / "permutation_importance.csv", index=False)
    plt.close(explain.plot_importance(importance, config.FIGURES_DIR / "permutation_importance.png"))

    shap_done = False
    if explain.shap_available():
        try:
            sample = X_test.sample(min(500, len(X_test)), random_state=config.RANDOM_STATE)
            explain.shap_summary_plot(best_model, X_train.sample(200, random_state=0), sample,
                                      config.FIGURES_DIR / "shap_summary.png")
            plt.close("all")
            shap_done = True
        except Exception as exc:  # SHAP is optional; never block training on it
            logger.warning("SHAP summary skipped: %s", exc)

    bands = evaluate.risk_band_table(y_test, test_proba[best_name])
    bands.to_csv(config.REPORTS_DIR / "risk_bands.csv", index=False)

    final_default = evaluate.compute_metrics(y_test, test_proba[best_name], 0.5)
    final_tuned = evaluate.compute_metrics(y_test, test_proba[best_name], threshold)
    thr_c = thr_cost[best_name]
    business = {
        "assumptions": config.BUSINESS_ASSUMPTIONS,
        "note": "Illustrative assumptions, not measured values.",
        "cost_threshold": thr_c,
        "net_benefit_test_at_cost_threshold": evaluate.expected_net_benefit(
            y_test, test_proba[best_name], thr_c),
        "net_benefit_test_at_f1_threshold": evaluate.expected_net_benefit(
            y_test, test_proba[best_name], threshold),
        "net_benefit_test_contact_everyone": evaluate.expected_net_benefit(
            y_test, np.ones(len(y_test)), 0.5),
        "net_benefit_test_contact_nobody": 0.0,
    }

    background = explain.background_sample(X_train)
    joblib.dump(best_model, config.MODEL_PATH)
    metadata = {
        "model_name": best_name,
        "best_params": best_params[best_name],
        "threshold": threshold,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": config.RANDOM_STATE,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
        "test_metrics_at_threshold": final_tuned,
        "test_metrics_at_0.5": final_default,
        "background": background.to_dict(orient="records"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    with open(config.METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    results = {
        "selected_model": best_name,
        "selection_rule": f"highest CV ROC-AUC; simplest model within {SELECTION_TOLERANCE} of best",
        "cv_roc_auc": cv_auc,
        "best_params": best_params,
        "xgboost_included": "XGBoost" in fitted,
        "shap_summary_generated": shap_done,
        "test_metrics_selected_at_f1_threshold": final_tuned,
        "test_metrics_selected_at_0.5": final_default,
        "risk_bands_test": bands.to_dict(orient="records"),
        "business_analysis": business,
        "top_features_permutation": importance.head(8).to_dict(orient="records"),
        "environment": metadata["versions"],
        "quick_mode": quick,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def _py(v):
    """Convert numpy scalars to plain Python for JSON."""
    return v.item() if isinstance(v, np.generic) else v


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate churn models.")
    parser.add_argument("--n-iter", type=int, default=25, help="random search iterations per model")
    parser.add_argument("--quick", action="store_true", help="tiny search, for smoke tests")
    parser.add_argument("--skip-eda", action="store_true", help="do not regenerate EDA figures")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        if not args.skip_eda:
            eda.run_eda()
        results = run(n_iter=args.n_iter, quick=args.quick)
    except (FileNotFoundError, data.DataValidationError) as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Done. Selected: %s | test AUC %.4f",
                results["selected_model"], results["test_metrics_selected_at_0.5"]["roc_auc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
