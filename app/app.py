"""
app.py
-------
Streamlit UI for the Credit Scoring Model.

Run locally with:
    pip install -r requirements.txt
    streamlit run app/app.py

Three tabs:
  1. Score an Applicant  - interactive form -> live prediction, score gauge,
                            risk tier, and a plain-English explanation.
  2. Model Performance    - precision/recall/F1/ROC-AUC for all 3 models,
                            confusion matrices, ROC curves.
  3. Batch Scoring        - upload a CSV of applicants, get scores for all.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

from features import engineer_features, align_columns
from predict import score_applicant, probability_to_score, score_to_tier, _load_artifacts

MODELS_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "model_comparison.json")

st.set_page_config(page_title="Credit Scoring Model", page_icon="💳", layout="wide")

TIER_COLORS = {
    "Poor": "#C1554B", "Fair": "#D4A24C", "Good": "#D7C24C",
    "Very Good": "#8FB14C", "Excellent": "#4C9A75",
}

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
st.sidebar.title("💳 Credit Scoring Model")
st.sidebar.markdown(
    "Predicts applicant creditworthiness from financial history using "
    "Logistic Regression, Decision Tree, and Random Forest classifiers."
)
if os.path.exists(os.path.join(MODELS_DIR, "metadata.joblib")):
    meta = joblib.load(os.path.join(MODELS_DIR, "metadata.joblib"))
    st.sidebar.success(f"Active model: **{meta['best_model_name']}**")
else:
    st.sidebar.error("No trained model found. Run `python3 src/train_model.py` first.")
    st.stop()

page = st.sidebar.radio("Navigate", ["Score an Applicant", "Model Performance", "Batch Scoring"])

# ---------------------------------------------------------------------
# Page 1: Score an Applicant
# ---------------------------------------------------------------------
if page == "Score an Applicant":
    st.title("Score an Applicant")
    st.caption("Enter applicant financial details to generate a live credit risk assessment.")

    with st.form("applicant_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Personal & Employment")
            age = st.number_input("Age", 18, 90, 34)
            annual_income = st.number_input("Annual income ($)", 0, 1_000_000, 62000, step=1000)
            employment_length_years = st.number_input("Years at current job", 0.0, 50.0, 5.0, step=0.5)
            home_ownership = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN"], index=1)

        with c2:
            st.subheader("Loan Request")
            loan_amount = st.number_input("Loan amount requested ($)", 500, 200000, 12000, step=500)
            loan_term_months = st.selectbox("Loan term (months)", [36, 60], index=0)
            purpose = st.selectbox(
                "Purpose",
                ["debt_consolidation", "home_improvement", "major_purchase", "medical", "business", "other"],
            )
            savings_balance = st.number_input("Liquid savings balance ($)", 0, 1_000_000, 5400, step=100)

        with c3:
            st.subheader("Credit History")
            existing_debt = st.number_input("Total existing debt ($)", 0, 1_000_000, 8000, step=500)
            monthly_debt_payments = st.number_input("Monthly debt payments ($)", 0, 50000, 320, step=10)
            credit_history_years = st.number_input("Length of credit history (years)", 0.0, 60.0, 9.0, step=0.5)
            num_open_accounts = st.number_input("Open credit accounts", 0, 50, 6)
            num_credit_inquiries_2yr = st.number_input("Hard inquiries (last 2 yrs)", 0, 30, 1)
            num_late_payments_2yr = st.number_input("Late payments 30+ days (last 2 yrs)", 0, 30, 0)
            num_derogatory_marks = st.number_input("Derogatory marks (bankruptcy/collections)", 0, 10, 0)
            credit_utilization = st.slider("Credit utilization ratio", 0.0, 1.0, 0.28, step=0.01)

        submitted = st.form_submit_button("Score this applicant", type="primary", use_container_width=True)

    if submitted:
        applicant = dict(
            age=age, annual_income=annual_income, employment_length_years=employment_length_years,
            home_ownership=home_ownership, loan_amount=loan_amount, loan_term_months=loan_term_months,
            existing_debt=existing_debt, monthly_debt_payments=monthly_debt_payments,
            credit_history_years=credit_history_years, num_open_accounts=num_open_accounts,
            num_credit_inquiries_2yr=num_credit_inquiries_2yr, num_late_payments_2yr=num_late_payments_2yr,
            num_derogatory_marks=num_derogatory_marks, credit_utilization=credit_utilization,
            savings_balance=savings_balance, purpose=purpose,
        )
        result = score_applicant(applicant)

        st.divider()
        r1, r2 = st.columns([1, 1.4])
        with r1:
            color = TIER_COLORS[result["risk_tier"]]
            st.markdown(
                f"""
                <div style="text-align:center; padding: 1.2rem; border-radius: 12px; background:#11182720; border:1px solid {color}55;">
                  <div style="font-size: 0.95rem; color:#888;">CREDIT SCORE</div>
                  <div style="font-size: 3.4rem; font-weight: 800; color:{color};">{result['credit_score']}</div>
                  <div style="font-size: 1.1rem; font-weight:600; color:{color};">{result['risk_tier']}</div>
                  <div style="margin-top:0.6rem; font-size:0.95rem;">
                    Decision: <b>{"✅ Approve" if result['prediction']=='Good Risk' else "❌ Decline / Manual Review"}</b>
                  </div>
                  <div style="font-size:0.85rem; color:#888;">
                    P(good risk) = {result['probability_good']:.1%} · model: {result['model_used']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.subheader("Top factors driving this score")
            factors_df = pd.DataFrame(result["top_factors"])
            factors_df["label"] = factors_df["feature"].str.replace("_", " ").str.title()
            fig, ax = plt.subplots(figsize=(5.5, 3))
            colors = ["#4C9A75" if d == "up" else "#C1554B" for d in factors_df["direction"]]
            ax.barh(factors_df["label"][::-1], factors_df["weight"][::-1], color=colors[::-1])
            ax.set_xlabel("Relative influence")
            fig.tight_layout()
            st.pyplot(fig)
            st.caption("Green = increased the score · Red = decreased the score")

# ---------------------------------------------------------------------
# Page 2: Model Performance
# ---------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    st.caption("Evaluated on a held-out 20% test set, plus 5-fold cross-validated ROC-AUC.")

    if not os.path.exists(REPORT_PATH):
        st.error("No report found. Run `python3 src/train_model.py` first.")
        st.stop()

    with open(REPORT_PATH) as f:
        report = json.load(f)

    metrics_df = pd.DataFrame(report["test_set_metrics"]).T
    metrics_df = metrics_df[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    metrics_df.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    st.subheader("Test-set metrics")
    st.dataframe(metrics_df.style.format("{:.3f}").highlight_max(axis=0, color="#1f6f5440"),
                 use_container_width=True)

    st.subheader("5-fold cross-validated ROC-AUC")
    cv_df = pd.DataFrame({
        name: {"mean": v["mean"], "std": v["std"]}
        for name, v in report["cross_validation_roc_auc"].items()
    }).T
    st.dataframe(cv_df.style.format("{:.4f}"), use_container_width=True)

    st.info(f"**Best model selected: {report['best_model']}** "
            f"· trained on {report['n_train']} rows, tested on {report['n_test']} rows, "
            f"{report['n_features']} engineered features.")

    st.subheader("ROC Curves")
    st.image(os.path.join(FIG_DIR, "roc_comparison.png"), use_container_width=False)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Logistic Regression**")
        st.image(os.path.join(FIG_DIR, "cm_logreg.png"))
    with c2:
        st.markdown("**Decision Tree**")
        st.image(os.path.join(FIG_DIR, "cm_dtree.png"))
    with c3:
        st.markdown("**Random Forest**")
        st.image(os.path.join(FIG_DIR, "cm_rf.png"))

    st.subheader("What drives the model")
    t1, t2 = st.tabs(["Logistic Regression coefficients", "Random Forest importance"])
    with t1:
        st.image(os.path.join(FIG_DIR, "logreg_coefficients.png"))
    with t2:
        st.image(os.path.join(FIG_DIR, "rf_importance.png"))

# ---------------------------------------------------------------------
# Page 3: Batch Scoring
# ---------------------------------------------------------------------
elif page == "Batch Scoring":
    st.title("Batch Scoring")
    st.caption(
        "Upload a CSV with the same columns as the training data "
        "(see `data/credit_data.csv` for the schema) to score many applicants at once."
    )

    sample = pd.read_csv(os.path.join(BASE_DIR, "data", "credit_data.csv")).drop(columns=["target"]).head(3)
    st.markdown("**Expected columns:**")
    st.dataframe(sample, use_container_width=True)

    uploaded = st.file_uploader("Upload applicant CSV", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        model, scaler, meta = _load_artifacts()
        engineered = engineer_features(df_in)
        aligned = align_columns(engineered, meta["feature_columns"])
        X = scaler.transform(aligned) if meta["needs_scaling"] else aligned.values
        probs = model.predict_proba(X)[:, 1]
        df_out = df_in.copy()
        df_out["probability_good"] = probs.round(4)
        df_out["credit_score"] = [probability_to_score(p) for p in probs]
        df_out["risk_tier"] = [score_to_tier(s) for s in df_out["credit_score"]]
        df_out["decision"] = np.where(probs >= 0.5, "Approve", "Decline / Review")

        st.success(f"Scored {len(df_out)} applicants.")
        st.dataframe(df_out, use_container_width=True)
        st.download_button(
            "Download scored CSV",
            df_out.to_csv(index=False).encode("utf-8"),
            file_name="scored_applicants.csv",
            mime="text/csv",
        )
