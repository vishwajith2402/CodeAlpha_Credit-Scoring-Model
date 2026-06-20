"""
features.py
------------
Feature engineering for the credit scoring pipeline.

Turns raw applicant fields into the feature set the model actually trains
on: ratios that underwriters care about (DTI, utilization), log-scaled
monetary fields (so a $250k earner doesn't dominate a linear model), and
one-hot encoded categoricals.
"""

import numpy as np
import pandas as pd

CATEGORICAL_COLS = ["home_ownership", "purpose"]

NUMERIC_RAW_COLS = [
    "age", "annual_income", "employment_length_years", "loan_amount",
    "loan_term_months", "existing_debt", "monthly_debt_payments",
    "credit_history_years", "num_open_accounts", "num_credit_inquiries_2yr",
    "num_late_payments_2yr", "num_derogatory_marks", "credit_utilization",
    "savings_balance",
]


def load_raw_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds derived features on top of the raw columns. Safe to call on a
    single-row DataFrame (e.g. for live predictions from the UI) as well
    as on the full training set.
    """
    out = df.copy()

    monthly_income = out["annual_income"] / 12
    monthly_loan_payment = out["loan_amount"] / out["loan_term_months"]

    # --- Core underwriting ratios --------------------------------------
    out["debt_to_income"] = (
        (out["monthly_debt_payments"] + monthly_loan_payment) / monthly_income.replace(0, np.nan)
    ).fillna(out["monthly_debt_payments"].max() / monthly_income.median())
    out["debt_to_income"] = out["debt_to_income"].clip(0, 3)

    out["loan_to_income"] = (out["loan_amount"] / out["annual_income"].replace(0, np.nan)).fillna(0).clip(0, 5)

    out["existing_debt_to_income"] = (
        out["existing_debt"] / out["annual_income"].replace(0, np.nan)
    ).fillna(0).clip(0, 5)

    out["savings_to_loan"] = (
        out["savings_balance"] / out["loan_amount"].replace(0, np.nan)
    ).fillna(0).clip(0, 10)

    # --- Payment history / behavioral signals ---------------------------
    out["delinquency_score"] = (
        out["num_late_payments_2yr"] * 1.0 + out["num_derogatory_marks"] * 2.0
    )

    out["inquiries_per_account"] = (
        out["num_credit_inquiries_2yr"] / (out["num_open_accounts"] + 1)
    ).clip(0, 5)

    out["avg_account_age"] = (
        out["credit_history_years"] / (out["num_open_accounts"] + 1)
    ).clip(0, 50)

    # --- Log-scaled monetary fields (reduce skew/outlier influence) ----
    for col in ["annual_income", "loan_amount", "existing_debt", "savings_balance"]:
        out[f"log_{col}"] = np.log1p(out[col].clip(lower=0))

    # --- One-hot encode categoricals ------------------------------------
    out = pd.get_dummies(out, columns=CATEGORICAL_COLS, drop_first=False)

    return out


def get_feature_columns(df_encoded: pd.DataFrame) -> list:
    """All model-ready feature columns (excludes target + raw id-like cols)."""
    drop_cols = {"target"}
    return [c for c in df_encoded.columns if c not in drop_cols]


def align_columns(df_encoded: pd.DataFrame, reference_columns: list) -> pd.DataFrame:
    """
    Ensures a (possibly single-row) engineered frame has exactly the
    columns the trained model expects, in the same order. Missing
    one-hot columns (e.g. a category not present in a single new row)
    are filled with 0; unexpected columns are dropped.
    """
    for col in reference_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    return df_encoded[reference_columns]
