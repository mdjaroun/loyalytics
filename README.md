# Loyalytics

*Customer churn prediction for telecom operators.*

Loyalytics is an end-to-end machine learning project that predicts which telecom customers are about to leave, explains why, and
suggests retention actions. It includes a leak-free scikit-learn pipeline, a model comparison, a Streamlit app,
automated tests, Docker and CI.

> **Headline result:** on a held-out test set of 1,409 customers the selected model reaches **ROC-AUC 0.845** and
> catches **75% of churners** (recall) with **56% precision**. The risk levels are well separated:
> observed churn is **5% / 23% / 57%** in the Low / Medium / High bands.

## 1. Business problem

Acquiring a customer costs far more than keeping one. A retention team has a limited budget and cannot call everyone, so it
needs to know **who** is likely to leave, **why**, and **what to offer**. This project turns customer attributes into a churn
probability, a risk level (Low / Medium / High), the main factors behind each score, and rule-based retention actions.

## 2. Data

* **Source:** IBM Telco Customer Churn sample dataset (7,043 customers, 21 columns), Apache-2.0.
  Full provenance and checksum in [`data/README.md`](data/README.md); `python scripts/download_data.py` re-downloads it.
* **Target:** `Churn` (26.5% of customers churned: 1,869 / 7,043).
* **Quality issues handled:** 11 blank `TotalCharges` values (all customers with `tenure = 0`, set to 0); no duplicates;
  categorical values validated against an allowed list.
* **Excluded feature:** `gender` (no relationship with churn, Cramér's V = 0.009, and a protected attribute).

## 3. Key findings from the exploratory analysis

![Churn by category](reports/figures/eda_churn_by_categories.png)

| Segment | Churn rate |
|---|---|
| Month-to-month contract | 42.7% (vs 11.3% one-year, 2.8% two-year) |
| Fiber optic internet | 41.9% (vs 19.0% DSL, 7.4% no internet) |
| Electronic check payment | 45.3% (vs 15-19% other methods) |
| No tech support / no online security | 41.6% / 41.8% (vs 15.2% / 14.6% with them) |
| Senior citizens | 41.7% (vs 23.6%) |

* Churners are much newer customers (median tenure **10 vs 38 months**) and pay more (**$74 vs $61** per month).
* Contract type is the strongest categorical association with churn (Cramér's V = 0.41).
* `tenure`/`TotalCharges` (r = 0.83) and `MonthlyCharges`/fiber (r = 0.79) are strongly correlated.
* These are associations, not causal effects. Details: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## 4. Methodology

```
raw customer row
   -> FeatureEngineer (add-on counts, auto-pay flag, month-to-month flag, family flag,
                       average billed per month, price ratio, tenure bucket)
   -> ColumnTransformer (StandardScaler + OneHotEncoder)
   -> classifier
```

* **No data leakage:** all feature engineering and preprocessing sit inside one `Pipeline`, so they are fitted on training
  folds only. A unit test checks that scaler statistics come from the training split.
* **Split:** stratified 80/20 (5,634 train / 1,409 test, `random_state=42`). The test set is used only once, at the end.
* **Models compared:** Logistic Regression, Random Forest and HistGradientBoosting (scikit-learn), plus XGBoost when installed
  (see Limitations). Each is tuned with `RandomizedSearchCV` (25 iterations, stratified 5-fold CV, ROC-AUC).
* **Class imbalance (27% / 73%):** class weights inside each model, compared with an unweighted logistic regression.
* **Model selection:** highest cross-validated ROC-AUC; among models within 0.002 of the best, the simplest is preferred.
* **Decision threshold:** chosen to maximise F1 on **out-of-fold training predictions**, never on the test set.
* **Interpretability:** permutation importance on raw inputs (global); per-customer analysis that resamples each input from
  the customer base (local); SHAP summary generated automatically when `shap` is installed.

## 5. Results (held-out test set, 1,409 customers)

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold |
|---|---|---|---|---|---|---|---|
| HistGradientBoosting | 0.849 | 0.844 | 0.538 | 0.757 | 0.629 | 0.763 | 0.55 |
| **Random Forest (selected)** | 0.847 | **0.845** | 0.556 | 0.751 | **0.639** | 0.775 | 0.56 |
| Logistic Regression (balanced) | 0.846 | 0.841 | 0.546 | 0.730 | 0.625 | 0.767 | 0.58 |
| Logistic Regression (no class weights) | 0.846 | 0.841 | 0.530 | 0.754 | 0.623 | 0.757 | 0.30 |

Precision / recall / F1 / accuracy are at each model's own tuned threshold. Full table including the metrics at the default
0.5 threshold: [`reports/model_comparison.csv`](reports/model_comparison.csv).

**Honest reading of these numbers**

* The three tuned models are practically tied (test AUC 0.841-0.845). With 1,409 test customers such gaps are within noise,
  so Random Forest is selected by the documented rule rather than because it is clearly superior.
* Class weights do not improve ROC-AUC, but at a 0.5 threshold they raise logistic-regression recall from 0.51 to 0.79.
  They also make probabilities less calibrated (Brier 0.167 weighted vs 0.138 unweighted), so use scores to *rank* customers.
* The simple logistic regression is only ~0.004 AUC behind, so much of the signal is captured by a simple linear model.

Selected model, test set at threshold 0.56: **ROC-AUC 0.845, accuracy 77.5%, precision 55.6%, recall 75.1%, F1 0.639**.
Confusion matrix: 811 true negatives, 224 false positives, 93 false negatives, 281 true positives.

![ROC curves](reports/figures/roc_curves.png)
![Confusion matrices](reports/figures/confusion_matrices.png)

**Risk bands validated on the test set**

| Band | Probability | Customers | Observed churn rate |
|---|---|---|---|
| Low | < 0.30 | 618 (44%) | 5.3% |
| Medium | 0.30-0.60 | 325 (23%) | 23.4% |
| High | >= 0.60 | 466 (33%) | 56.9% |

**What drives predictions** (permutation importance, drop in AUC): `Contract` (0.102), `tenure` (0.037),
`InternetService` (0.017), `TotalCharges` (0.009), `OnlineSecurity` (0.006).

![Permutation importance](reports/figures/permutation_importance.png)

### Illustrative business value

With *assumed* figures (not measured): $50 per retention contact, $600 customer value, 30% of contacted churners retained,
contacting customers above the threshold would yield a net benefit of about **$25,300 on the test set**, versus **-$3,100**
for contacting everyone. The assumptions are defined in `src/churn/config.py`; replace them with real numbers before drawing any
business conclusion.

## 6. Streamlit application

Pages: **Dataset overview**, **Explore** (churn rate for 18 features, riskiest two-feature segments, revenue of churned customers - plain counts on the real data), **Model performance** (metrics, ROC, confusion matrices, calibration, risk
bands, importance), **Predict a customer** (form, risk gauge, per-customer drivers, retention actions), **About**.

Example output of the app's chart functions for a new fiber customer on a month-to-month contract
(estimated churn probability 87%, High risk):

![Risk gauge](docs/example_risk_gauge.png)
![Local explanation](docs/example_local_explanation.png)

### Interface preview

The screenshots below come from an HTML replica of the interface driven by the real model outputs (the Streamlit app itself
could not be opened in a browser in the environment where this project was created, so replace these with your own
screenshots of `streamlit run app/streamlit_app.py`). The theme in `.streamlit/config.toml` and `src/churn/theme.py`
uses the same palette.

![Web layout](docs/screenshots/web_lumen_score.png)
![Mobile layout](docs/screenshots/mob_lumen_score.png)

## 7. Project structure

```
loyalytics/
├── app/streamlit_app.py        # Streamlit UI (thin layer over src/churn)
├── src/churn/
│   ├── config.py               # paths, columns, constants, business assumptions
│   ├── data.py                 # loading, validation, cleaning, split
│   ├── features.py             # FeatureEngineer + preprocessing pipeline
│   ├── train.py                # tuning, comparison, selection, saving (python -m churn.train)
│   ├── evaluate.py             # metrics, thresholds, ROC / confusion / calibration plots
│   ├── explain.py              # permutation importance, local explanation, optional SHAP
│   ├── predict.py              # model loading and inference with input validation
│   ├── recommend.py            # rule-based retention actions
│   ├── eda.py / viz.py         # EDA figures and app charts
│   ├── segments.py / theme.py  # segment counts (Explore page) and shared palette
├── tests/                      # pytest suite (39 tests)
├── notebooks/                  # 01_eda, 02_modeling_results (executed)
├── models/                     # churn_model.joblib, metadata.json
├── reports/                    # metrics.json, model_comparison.csv, figures/
├── data/raw/                   # dataset + provenance
├── scripts/                    # download_data.py, build_notebooks.py
├── Dockerfile  requirements.txt  .github/workflows/ci.yml
```

## 8. Installation and usage

```bash
# Python 3.12 is recommended (see note below)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py          # optional: dataset is already in the repo
python -m pytest -q                       # run the tests
PYTHONPATH=src python -m churn.train      # retrain (EDA figures + models + reports), ~5 minutes
streamlit run app/streamlit_app.py        # launch the app on http://localhost:8501
```

Docker: `docker build -t churn-app . && docker run -p 8501:8501 churn-app`

*Note on Python versions:* the project was developed and tested on Python 3.13. Python 3.12 is recommended because
`xgboost`, `shap` (and its `numba` dependency) are most reliably available there; use a dedicated virtual environment.

## 9. Limitations

* **Not all components were executed in the development environment.** XGBoost, SHAP and Streamlit could not be installed
  there. The code for XGBoost/SHAP is included and activates automatically when the packages are installed, but **the results
  above come from a run without XGBoost** and no SHAP plot was generated. Retraining locally (`python -m churn.train`) will add
  XGBoost to the comparison and may slightly change the numbers or the selected model; the reports are regenerated.
  The Streamlit UI was checked with a stubbed-module smoke test (all pages and the prediction flow execute without errors),
  not in a real browser, and no screenshots are included. The Dockerfile was not built.
* Single static public dataset from a fictional operator: no time dimension, so no temporal validation; real deployments
  face drift and delayed labels.
* Churn is *predicted*, not explained causally; retention rules are heuristics that should be validated by A/B tests.
* `SeniorCitizen` is kept as a feature and is a sensitive attribute; a production system would need a fairness review.
* Probabilities from class-weighted models are not calibrated; business-value figures rely on assumed costs.
* The saved model requires `scikit-learn==1.9.1` (pinned); with another version, retrain with `python -m churn.train`.

## 10. Possible improvements

Add XGBoost/LightGBM tuning with Optuna, probability calibration (isotonic/Platt), uplift modelling to target customers who
*respond* to an offer, survival analysis for time-to-churn, a FastAPI scoring service with MLflow tracking, drift monitoring,
and fairness metrics across demographic groups.

## 11. Short descriptions for CV / LinkedIn

**CV (one line):** *Loyalytics - customer churn prediction (Python, scikit-learn, Streamlit): leak-free ML pipeline on 7,043 telecom
customers; compared Logistic Regression, Random Forest and Gradient Boosting (test ROC-AUC 0.845, recall 75%); risk
scoring, explainability, retention recommendations, pytest suite, Docker and GitHub Actions CI.*

**LinkedIn:** Built Loyalytics, an end-to-end customer churn prediction project: data cleaning and validation, exploratory analysis, a leak-free
scikit-learn pipeline with cross-validated tuning, class-imbalance handling and a threshold chosen without touching the test
set. The selected model reaches ROC-AUC 0.845 and identifies 75% of churners; its Low/Medium/High risk bands show observed
churn of 5%/23%/57%. Delivered a Streamlit app with per-customer explanations and retention actions, 39 automated tests, Docker
and CI.

## License and attribution

Code: MIT ([LICENSE](LICENSE)). Data: IBM Telco Customer Churn sample dataset, Apache-2.0 (see [`data/README.md`](data/README.md)).
