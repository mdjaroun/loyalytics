"""Build the analysis notebooks WITH executed outputs, without needing Jupyter.

Each code cell is executed in a shared namespace; stdout and matplotlib figures are stored as
regular notebook outputs. Run: python scripts/build_notebooks.py
You can of course also open and re-run the notebooks in Jupyter / VS Code.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MD, CODE = "markdown", "code"

EDA_CELLS = [
    (MD, """# 01 - Exploratory data analysis

**Goal:** understand the IBM Telco Customer Churn data, check its quality and identify who churns.

Source: IBM `telco-customer-churn-on-icp4d` repository (Apache-2.0), 7,043 customers, 21 columns."""),
    (CODE, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from churn import config, data, eda
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 160)
raw = data.load_raw()
print(raw.shape)
print(raw.dtypes.to_string())"""),
    (MD, "## 1. Data quality"),
    (CODE, """blank = raw["TotalCharges"].astype(str).str.strip() == ""
print("Blank TotalCharges:", int(blank.sum()))
print(raw.loc[blank, ["customerID", "tenure", "MonthlyCharges", "Contract", "Churn"]].to_string())
print("Missing values (NaN):", int(raw.isna().sum().sum()))
print("Duplicated rows:", int(raw.duplicated().sum()), "| duplicated ids:", int(raw.customerID.duplicated().sum()))"""),
    (MD, """**Findings.** There are no NaN values and no duplicates. `TotalCharges` is stored as text because 11 rows
contain a blank string. All 11 have `tenure == 0` (customers not billed yet), so they are set to 0 rather than dropped
or imputed. Everything else is consistent with the allowed category values (validated in `churn.data`)."""),
    (CODE, """df = data.clean(raw)
print(df.shape, "| churn rate:", round(df.Churn.mean(), 4))
print(df.describe().round(2).T.to_string())"""),
    (MD, "## 2. Target and numeric variables"),
    (CODE, """eda.plot_target_balance(df); plt.show()
eda.plot_numeric_distributions(df); plt.show()
s = eda.summary_statistics(df)
print("Median tenure - churned:", s["median_tenure_churned"], "| stayed:", s["median_tenure_stayed"])
print("Mean monthly charge - churned: %.2f | stayed: %.2f" % (s["mean_monthly_churned"], s["mean_monthly_stayed"]))
print("Mann-Whitney p (tenure): %.2e | p (monthly charges): %.2e" % (s["mannwhitney_p_tenure"], s["mannwhitney_p_monthly"]))"""),
    (MD, """**Findings.** About 26.5% of customers churn (moderate imbalance, handled with class weights).
Churners are much newer (median tenure 10 vs 38 months) and pay more per month (~$74 vs ~$61). Both differences are
highly significant (Mann-Whitney U)."""),
    (MD, "## 3. Categorical drivers"),
    (CODE, """eda.plot_churn_by_categories(df); plt.show()
for col in ["Contract", "InternetService", "PaymentMethod"]:
    print(eda.churn_rate_by(df, col).round(3).to_string(index=False), "\\n")"""),
    (CODE, """eda.plot_tenure_curve(df); plt.show()
eda.plot_monthly_charges_by_contract(df); plt.show()"""),
    (MD, """**Findings.** Month-to-month contracts (43%), fiber optic (42%), electronic check (45%), no tech support (42%) and
no online security (42%) are all far above the 26.5% average, whereas two-year contracts churn at only 3%.
Churn drops steadily with tenure. `gender` has no effect (26.9% vs 26.2%)."""),
    (MD, "## 4. Association with churn and correlations"),
    (CODE, """for k, v in s["cramers_v_with_churn"].items():
    print(f"{k:18s} Cramer's V = {v:.3f}")
eda.plot_correlation_heatmap(df); plt.show()"""),
    (MD, """**Findings.** Contract type is the strongest categorical association (V = 0.41), followed by online security, tech support,
internet service and payment method. `gender` is ~0 (V = 0.009) and is therefore excluded from the model (it is also a
protected attribute). `tenure` and `TotalCharges` are strongly correlated (0.83) and `MonthlyCharges` and fiber optic too
(0.79): this is why regularised / tree-based models are preferable to an unregularised linear model.
Correlation is not causation: contract type, tenure and services are entangled."""),
]

MODEL_CELLS = [
    (MD, """# 02 - Modelling results

This notebook reads the artifacts produced by `python -m churn.train` (it does not retrain), shows the
comparison, and demonstrates single-customer scoring and interpretation.

**Protocol.** Stratified 80/20 split. Preprocessing and feature engineering live inside the sklearn `Pipeline`
(no leakage). Hyper-parameters are tuned by 5-fold stratified CV on the training set. The model is selected on CV ROC-AUC,
the decision threshold on out-of-fold training predictions, and the test set is used once for the final numbers."""),
    (CODE, """import json, pandas as pd
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from churn import config, predict, explain, recommend
pd.set_option("display.width", 200)
comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
print(comp.round(3).to_string(index=False))"""),
    (MD, """**Reading the table.** The three tuned models are practically tied (test ROC-AUC 0.841-0.845); with 1,409 test
customers these differences are within noise. Class weights barely change ROC-AUC (ranking quality) but raise recall at the
0.5 threshold from 0.51 to 0.79 for logistic regression, at the cost of worse calibration (higher Brier score)."""),
    (CODE, """metrics = json.load(open(config.METRICS_PATH))
print("Selected:", metrics["selected_model"], "|", metrics["selection_rule"])
print(json.dumps(metrics["test_metrics_selected_at_f1_threshold"], indent=2))
print(pd.DataFrame(metrics["risk_bands_test"]).round(3).to_string(index=False))"""),
    (CODE, """for name in ["roc_curves.png", "confusion_matrices.png", "calibration.png", "permutation_importance.png"]:
    plt.figure(figsize=(12, 5)); plt.imshow(mpimg.imread(config.FIGURES_DIR / name)); plt.axis("off"); plt.show()"""),
    (MD, """**Interpretation.** Contract type is by far the most important input (drop of ~0.10 AUC when shuffled), followed by tenure and
internet service. Risk bands are meaningful: observed churn is about 5% in the Low band, 23% in Medium and 57% in High."""),
    (CODE, """pipe, meta = predict.load_artifacts()
customer = {"SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3, "PhoneService": "Yes",
            "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0}
res = predict.predict_churn(pipe, customer, meta["threshold"])
print("Churn probability: %.1f%% -> %s risk" % (100 * res["probability"], res["risk_level"]))
eff = explain.local_explanation(pipe, res["frame"], predict.background_frame(meta))
print(eff.head(6).round(3).to_string(index=False))
for r in recommend.recommend(customer, res["risk_level"])[:4]:
    print("-", r["action"])"""),
]


def run_cells(cells):
    ns: dict = {}
    nb_cells, count = [], 0
    for kind, src in cells:
        if kind == MD:
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)})
            continue
        count += 1
        outputs = []
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<cell {count}>", "exec"), ns)  # noqa: S102
        except Exception:  # surface failures instead of storing a broken notebook
            traceback.print_exc()
            raise
        if buf.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
        for num in plt.get_fignums():
            fig = plt.figure(num)
            img = io.BytesIO()
            fig.savefig(img, format="png", dpi=110, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(img.getvalue()).decode(),
                                     "text/plain": ["<Figure>"]}})
        plt.close("all")
        nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": count,
                         "outputs": outputs, "source": src.splitlines(True)})
    return {
        "cells": nb_cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out_dir = ROOT / "notebooks"
    out_dir.mkdir(exist_ok=True)
    for name, cells in {"01_eda.ipynb": EDA_CELLS, "02_modeling_results.ipynb": MODEL_CELLS}.items():
        nb = run_cells(cells)
        (out_dir / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print("wrote", out_dir / name)


if __name__ == "__main__":
    main()
