"""Streamlit application: churn dashboard, model report and single-customer scoring.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import config, data, eda, explain, predict, recommend, segments, viz  # noqa: E402
from churn.data import DataValidationError  # noqa: E402

st.set_page_config(page_title="Loyalytics", page_icon="📉", layout="wide")

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em; color: #20193A;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E4E0F4; border-radius: 16px;
    padding: 14px 18px; box-shadow: 0 1px 2px rgba(60, 40, 140, .05);}
[data-testid="stMetricLabel"] {text-transform: uppercase; letter-spacing: .06em; font-size: .72rem;}
[data-testid="stSidebar"] {background: #FFFFFF; border-right: 1px solid #E4E0F4;}
.risk-card {border-radius: 20px; padding: 1.3rem 1.5rem; color: white; margin-bottom: .5rem;
    box-shadow: 0 10px 30px -12px rgba(60, 40, 140, .35);}
.risk-Low {background: linear-gradient(135deg, #16A37F, #0E8FB0);}
.risk-Medium {background: linear-gradient(135deg, #E59A0B, #E0757B);}
.risk-High {background: linear-gradient(135deg, #E0457B, #7357F6);}
.risk-card h2 {margin: 0; color: white;} .risk-card p {margin: .2rem 0 0 0; opacity: .95;}
.eyebrow {color: #0E8FB0; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return predict.load_artifacts()


@st.cache_data(show_spinner="Loading data...")
def get_data() -> pd.DataFrame:
    return data.load_clean()


@st.cache_data
def get_reports():
    import json

    out = {}
    for key, path in {"metrics": config.METRICS_PATH, "eda": config.REPORTS_DIR / "eda_summary.json"}.items():
        out[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    comp = config.REPORTS_DIR / "model_comparison.csv"
    out["comparison"] = pd.read_csv(comp) if comp.exists() else None
    return out


def show_figure(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def show_image_if_exists(name: str, caption: str) -> None:
    path = config.FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)


# ----------------------------------------------------------------------------- pages
def page_overview() -> None:
    st.title("📊 Dataset overview")
    st.caption("IBM Telco Customer Churn dataset - 7,043 customers of a fictional telecom operator.")
    df = get_data()
    churn_rate = df[config.TARGET].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churned", f"{int(df[config.TARGET].sum()):,}")
    c3.metric("Churn rate", f"{churn_rate:.1%}")
    c4.metric("Avg monthly charge", f"${df['MonthlyCharges'].mean():.2f}")

    st.subheader("Who churns?")
    options = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
               "PaperlessBilling", "Partner", "Dependents", "SeniorCitizen"]
    left, right = st.columns([1, 2])
    column = left.selectbox("Segment by", options)
    table = eda.churn_rate_by(df, column)
    left.dataframe(table.rename(columns={"churn_rate": "churn rate"}).style.format(
        {"churn rate": "{:.1%}", "customers": "{:,}"}), hide_index=True, use_container_width=True)
    with right:
        show_figure(viz.churn_rate_bar(table, column, churn_rate))

    st.subheader("Tenure and charges")
    a, b = st.columns(2)
    with a:
        show_image_if_exists("eda_tenure_curve.png", "Churn rate falls steadily with tenure")
    with b:
        show_image_if_exists("eda_correlation_heatmap.png", "Correlation matrix")
    with st.expander("Browse the cleaned data"):
        st.dataframe(df.head(200), use_container_width=True)


def page_explore() -> None:
    st.title("🔎 Explore the customer base")
    st.caption("Every number on this page is a plain count on the real dataset - no model involved.")
    df = segments.add_bands(get_data())
    overall = df[config.TARGET].mean()
    rev = segments.revenue_at_risk(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Monthly revenue", f"${rev['monthly_revenue_total']:,.0f}")
    c2.metric("Revenue of churned customers", f"${rev['monthly_revenue_churned']:,.0f}")
    c3.metric("Share of revenue lost", f"{rev['share_lost']:.1%}")

    st.subheader("Churn rate by feature")
    features = segments.categorical_features(df) + ["TenureBand", "ChargeBand"]
    left, right = st.columns([1, 2])
    column = left.selectbox("Feature", features, index=features.index("Contract"))
    table = segments.churn_by_feature(df, column).rename(columns={"value": column})
    left.dataframe(
        table.assign(churn_rate=table["churn_rate"]).rename(columns={"churn_rate": "churn rate"})
        .style.format({"churn rate": "{:.1%}", "customers": "{:,}", "churned": "{:,}"}),
        hide_index=True, use_container_width=True)
    with right:
        show_figure(viz.churn_rate_bar(table.sort_values("churn_rate", ascending=False), column, overall))

    st.subheader("Riskiest two-feature segments")
    top = segments.top_segments(df)
    st.dataframe(top.rename(columns={"churn_rate": "churn rate"}).style.format(
        {"churn rate": "{:.1%}", "customers": "{:,}", "churned": "{:,}"}),
        hide_index=True, use_container_width=True)
    st.caption("Segments with at least 100 customers. Observed rates in this dataset, not predictions.")


def page_models() -> None:
    st.title("🧪 Model performance")
    try:
        _, meta = get_model()
    except predict.ModelNotFoundError as exc:
        st.error(str(exc))
        return
    reports = get_reports()
    metrics = reports["metrics"]
    tm = meta["test_metrics_at_threshold"]
    st.success(f"Deployed model: **{meta['model_name']}** (trained {meta['trained_at_utc'][:10]}, "
               f"decision threshold {meta['threshold']:.2f}, chosen on out-of-fold training data)")
    c = st.columns(5)
    c[0].metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
    c[1].metric("Recall", f"{tm['recall']:.1%}")
    c[2].metric("Precision", f"{tm['precision']:.1%}")
    c[3].metric("F1-score", f"{tm['f1']:.3f}")
    c[4].metric("Accuracy", f"{tm['accuracy']:.1%}")
    st.caption("Metrics computed once on a held-out test set that was never used for tuning, "
               "model selection or threshold selection.")

    if reports["comparison"] is not None:
        st.subheader("Model comparison")
        st.dataframe(reports["comparison"].style.format(precision=3), hide_index=True,
                     use_container_width=True)
        st.caption("Differences between models are small (a few thousandths of AUC) and within "
                   "the noise of a single test split.")
    t1, t2, t3 = st.tabs(["ROC curves", "Confusion matrices", "Calibration"])
    with t1:
        show_image_if_exists("roc_curves.png", "ROC curves on the test set")
    with t2:
        show_image_if_exists("confusion_matrices.png", "Confusion matrices at each model's threshold")
    with t3:
        show_image_if_exists("calibration.png", "Predicted probability vs observed churn rate")

    if metrics:
        st.subheader("Do the risk levels mean something?")
        bands = pd.DataFrame(metrics["risk_bands_test"])
        st.dataframe(bands.style.format({"share_of_customers": "{:.1%}", "observed_churn_rate": "{:.1%}"}),
                     hide_index=True, use_container_width=True)
    st.subheader("Global drivers of churn")
    show_image_if_exists("permutation_importance.png", "Permutation importance")
    show_image_if_exists("shap_summary.png", "SHAP summary")


def page_predict() -> None:
    st.title("🎯 Predict a customer's churn risk")
    try:
        pipeline, meta = get_model()
    except predict.ModelNotFoundError as exc:
        st.error(str(exc))
        return

    cv = config.CATEGORY_VALUES
    with st.form("customer_form"):
        st.subheader("Customer profile")
        c1, c2, c3 = st.columns(3)
        senior = c1.selectbox("Senior citizen", ["No", "Yes"])
        partner = c1.selectbox("Has partner", cv["Partner"], index=1)
        dependents = c1.selectbox("Has dependents", cv["Dependents"], index=1)
        tenure = c2.slider("Tenure (months)", 0, 72, 6)
        contract = c2.selectbox("Contract", cv["Contract"])
        payment = c2.selectbox("Payment method", cv["PaymentMethod"])
        paperless = c3.selectbox("Paperless billing", cv["PaperlessBilling"])
        monthly = c3.number_input("Monthly charges ($)", 18.0, 120.0, 80.0, step=0.5)
        st.subheader("Services")
        s1, s2, s3 = st.columns(3)
        phone = s1.selectbox("Phone service", cv["PhoneService"])
        lines = s1.selectbox("Multiple lines", cv["MultipleLines"], index=1)
        internet = s1.selectbox("Internet service", cv["InternetService"], index=1)
        security = s2.selectbox("Online security", cv["OnlineSecurity"], index=1)
        backup = s2.selectbox("Online backup", cv["OnlineBackup"], index=1)
        protection = s2.selectbox("Device protection", cv["DeviceProtection"], index=1)
        support = s3.selectbox("Tech support", cv["TechSupport"], index=1)
        tv = s3.selectbox("Streaming TV", cv["StreamingTV"], index=1)
        movies = s3.selectbox("Streaming movies", cv["StreamingMovies"], index=1)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if not submitted:
        st.info("Fill in the profile and press **Predict churn risk**.")
        return

    customer = {
        "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
    }
    # Internal consistency: services that need internet / phone must be set accordingly.
    problems = []
    if internet == "No" and any(v != "No internet service" for v in
                                [security, backup, protection, support, tv, movies]):
        problems.append("With no internet service, add-on services must be 'No internet service'.")
    if internet != "No" and any(v == "No internet service" for v in
                                [security, backup, protection, support, tv, movies]):
        problems.append("'No internet service' is only valid when Internet service is 'No'.")
    if phone == "No" and lines != "No phone service":
        problems.append("Without phone service, 'Multiple lines' must be 'No phone service'.")
    if phone == "Yes" and lines == "No phone service":
        problems.append("'No phone service' is only valid when Phone service is 'No'.")
    if problems:
        for p in problems:
            st.warning(p)
        return

    try:
        result = predict.predict_churn(pipeline, customer, meta["threshold"])
    except DataValidationError as exc:
        st.error(f"Invalid input: {exc}")
        return

    prob, risk = result["probability"], result["risk_level"]
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown(
            f'<div class="risk-card risk-{risk}"><h2>{risk} risk</h2>'
            f"<p>Estimated churn probability: <b>{prob:.1%}</b></p></div>",
            unsafe_allow_html=True,
        )
        st.caption("Probabilities come from a class-weighted model: use them to rank customers "
                   "and to read the risk band, rather than as exact frequencies.")
    with right:
        show_figure(viz.risk_gauge(prob))

    st.subheader("Why this prediction?")
    st.caption("Each bar shows how much the probability changes if that attribute is replaced by "
               "the values seen across our customer base. Red = pushes churn risk up.")
    effects = explain.local_explanation(pipeline, result["frame"], predict.background_frame(meta))
    show_figure(viz.local_effects_chart(effects))

    st.subheader("Recommended retention actions")
    for item in recommend.recommend(customer, risk):
        with st.expander(f"{item['action']}", expanded=item["priority"] <= 1):
            st.write(item["detail"])
    st.caption("Recommendations are rule-based heuristics derived from the exploratory analysis; "
               "they are associations, not proven causal effects. Validate with A/B tests.")


def page_about() -> None:
    st.title("ℹ️ About")
    st.markdown(
        """
**Data** - IBM Telco Customer Churn sample dataset (Apache-2.0), 7,043 customers, 21 columns.

**Method** - leak-free scikit-learn pipeline (feature engineering, scaling, one-hot encoding),
stratified train/test split, randomized hyper-parameter search with 5-fold cross-validation,
class weights for the 27% / 73% imbalance, decision threshold chosen on out-of-fold predictions.

**Limitations** - a single public, static sample dataset of a fictional operator; no time dimension;
churn is predicted, not explained causally; the gender column is deliberately excluded.
"""
    )


PAGES = {
    "Dataset overview": page_overview,
    "Explore": page_explore,
    "Model performance": page_models,
    "Predict a customer": page_predict,
    "About": page_about,
}


def main() -> None:
    st.sidebar.title("📉 Loyalytics")
    st.sidebar.caption("Customer churn prediction")
    choice = st.sidebar.radio("Navigate", list(PAGES))
    st.sidebar.caption("Portfolio project - Telco customer churn")
    try:
        PAGES[choice]()
    except FileNotFoundError as exc:
        st.error(str(exc))


main()
