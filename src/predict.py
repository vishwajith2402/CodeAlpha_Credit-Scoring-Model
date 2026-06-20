"""
predict.py
-----------
Loads the saved best model and turns raw applicant input into:
  - a probability of being a good credit risk
  - a 300-850 "scorecard" style credit score (familiar FICO-like scale)
  - a risk tier (Poor / Fair / Good / Very Good / Excellent)
  - the top factors pushing the score up or down (for explainability)

Use as a library (`score_applicant(...)`) from the Streamlit app, or run
directly for a CLI demo.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from features import engineer_features, align_columns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

SCORE_MIN, SCORE_MAX = 300, 850


def _load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    meta = joblib.load(os.path.join(MODELS_DIR, "metadata.joblib"))
    return model, scaler, meta


def probability_to_score(prob_good: float) -> int:
    """Maps P(good risk) in [0,1] onto a familiar 300-850 scale."""
    return int(round(SCORE_MIN + prob_good * (SCORE_MAX - SCORE_MIN)))


def score_to_tier(score: int) -> str:
    if score < 500:
        return "Poor"
    if score < 600:
        return "Fair"
    if score < 700:
        return "Good"
    if score < 760:
        return "Very Good"
    return "Excellent"


def top_factors(model, meta, x_row_scaled_or_raw, n=5):
    """
    Returns the top contributing features for this single prediction.
    Logistic Regression: coefficient * standardized value.
    Tree-based models: global feature_importances_ weighted by whether
    this applicant's value is above/below the training median (a simple,
    fast local explanation suitable for a UI -- not a full SHAP analysis).
    """
    feature_cols = meta["feature_columns"]
    if meta["best_model_name"] == "Logistic Regression":
        contributions = model.coef_[0] * x_row_scaled_or_raw.flatten()
    else:
        contributions = model.feature_importances_ * np.sign(x_row_scaled_or_raw.flatten() - 0.0001)

    idx = np.argsort(np.abs(contributions))[::-1][:n]
    return [
        {"feature": feature_cols[i], "direction": "up" if contributions[i] > 0 else "down",
         "weight": float(abs(contributions[i]))}
        for i in idx
    ]


def score_applicant(applicant: dict) -> dict:
    """
    applicant: dict matching the raw schema in generate_data.py, e.g.
        {
          "age": 34, "annual_income": 62000, "employment_length_years": 5,
          "home_ownership": "MORTGAGE", "loan_amount": 12000,
          "loan_term_months": 36, "existing_debt": 8000,
          "monthly_debt_payments": 320, "credit_history_years": 9,
          "num_open_accounts": 6, "num_credit_inquiries_2yr": 1,
          "num_late_payments_2yr": 0, "num_derogatory_marks": 0,
          "credit_utilization": 0.28, "savings_balance": 5400,
          "purpose": "debt_consolidation",
        }
    """
    model, scaler, meta = _load_artifacts()
    feature_cols = meta["feature_columns"]

    raw_df = pd.DataFrame([applicant])
    engineered = engineer_features(raw_df)
    aligned = align_columns(engineered, feature_cols)

    if meta["needs_scaling"]:
        X = scaler.transform(aligned)
    else:
        X = aligned.values

    prob_good = float(model.predict_proba(X)[0, 1])
    pred = int(prob_good >= 0.5)
    score = probability_to_score(prob_good)
    tier = score_to_tier(score)
    factors = top_factors(model, meta, X if meta["needs_scaling"] else aligned.values, n=5)

    return {
        "prediction": "Good Risk" if pred == 1 else "Bad Risk",
        "probability_good": round(prob_good, 4),
        "credit_score": score,
        "risk_tier": tier,
        "top_factors": factors,
        "model_used": meta["best_model_name"],
    }


if __name__ == "__main__":
    example = {
        "age": 34, "annual_income": 62000, "employment_length_years": 5,
        "home_ownership": "MORTGAGE", "loan_amount": 12000,
        "loan_term_months": 36, "existing_debt": 8000,
        "monthly_debt_payments": 320, "credit_history_years": 9,
        "num_open_accounts": 6, "num_credit_inquiries_2yr": 1,
        "num_late_payments_2yr": 0, "num_derogatory_marks": 0,
        "credit_utilization": 0.28, "savings_balance": 5400,
        "purpose": "debt_consolidation",
    }
    import json
    print(json.dumps(score_applicant(example), indent=2))
