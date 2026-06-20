"""
generate_data.py
-----------------
Generates a realistic synthetic credit-applicant dataset.

Why synthetic data?
A public dataset wasn't supplied, and most real credit-bureau datasets
(German Credit, LendingClub, Home Credit, etc.) are either too small, too
dated, or carry license restrictions. This generator builds a dataset with
the SAME feature set and statistical relationships you'd find in a real
credit-risk file, so the rest of the pipeline (feature engineering, model
training, evaluation) works unchanged if you swap in real data later.

To use your own data instead: replace the CSV produced here with a real
file that has the same column names (see COLUMN DESCRIPTIONS below), or
edit `load_raw_data()` in features.py to point at your source.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42


def generate_credit_dataset(n_samples: int = 8000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generates a synthetic credit-applicant dataset.

    COLUMN DESCRIPTIONS
    --------------------
    age                         Applicant age (years)
    annual_income               Gross annual income (USD)
    employment_length_years     Years at current job
    home_ownership               RENT / MORTGAGE / OWN
    loan_amount                 Requested loan amount (USD)
    loan_term_months            Loan term (36 or 60)
    existing_debt                Total of all current debt balances (USD)
    monthly_debt_payments        Sum of monthly minimum payments owed (USD)
    credit_history_years         Length of credit history (years)
    num_open_accounts            Number of currently open credit lines
    num_credit_inquiries_2yr     Hard credit inquiries in the last 2 years
    num_late_payments_2yr        Late payments (30+ days) in last 2 years
    num_derogatory_marks         Bankruptcies, collections, charge-offs on file
    credit_utilization           Revolving balance / revolving limit (0-1)
    savings_balance               Liquid savings (USD)
    purpose                       debt_consolidation / home_improvement /
                                   major_purchase / medical / business / other
    target                        1 = GOOD credit risk (repays), 0 = BAD
                                   credit risk (defaults / serious delinquency)
    """
    rng = np.random.default_rng(seed)

    # ---- Demographics & employment -----------------------------------
    age = np.clip(rng.normal(40, 12, n_samples), 19, 75).round().astype(int)
    employment_length_years = np.clip(
        rng.gamma(shape=2.0, scale=3.0, size=n_samples), 0, 40
    ).round(1)

    # Income correlates loosely with age/experience, plus noise
    base_income = 28000 + age * 450 + employment_length_years * 900
    annual_income = np.clip(
        base_income + rng.normal(0, 16000, n_samples), 12000, 350000
    ).round(-2)

    home_ownership = rng.choice(
        ["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.40, 0.42, 0.18]
    )

    # ---- Credit history -------------------------------------------------
    credit_history_years = np.clip(
        (age - 18) * rng.uniform(0.25, 0.9, n_samples), 0, 50
    ).round(1)

    num_open_accounts = np.clip(
        rng.poisson(lam=5 + credit_history_years / 6, size=n_samples), 0, 30
    )

    num_credit_inquiries_2yr = np.clip(
        rng.poisson(lam=1.4, size=n_samples), 0, 15
    )

    # Late payments rise for thinner files / more inquiries (credit-seeking
    # behavior under stress) and fall with longer history
    late_pay_lambda = np.clip(
        0.9 + num_credit_inquiries_2yr * 0.28 - credit_history_years * 0.03,
        0.02, None,
    )
    num_late_payments_2yr = rng.poisson(lam=late_pay_lambda, size=n_samples)

    derog_prob = np.clip(0.03 + num_late_payments_2yr * 0.045, 0, 0.85)
    num_derogatory_marks = rng.binomial(3, derog_prob)

    credit_utilization = np.clip(
        rng.beta(2.0, 3.2, n_samples)
        + num_late_payments_2yr * 0.03
        - np.clip((annual_income - 50000) / 700000, -0.1, 0.15),
        0.0, 1.0,
    ).round(3)

    # ---- Debt & loan request -----------------------------------------
    existing_debt = np.clip(
        annual_income * rng.uniform(0.02, 0.55, n_samples)
        + num_open_accounts * rng.uniform(300, 1800, n_samples),
        0, None,
    ).round(-2)

    monthly_debt_payments = np.clip(
        existing_debt * rng.uniform(0.018, 0.045, n_samples), 0, None
    ).round(0)

    loan_amount = np.clip(
        rng.lognormal(mean=9.2, sigma=0.55, size=n_samples), 1000, 60000
    ).round(-2)

    loan_term_months = rng.choice([36, 60], size=n_samples, p=[0.65, 0.35])

    savings_balance = np.clip(
        rng.lognormal(mean=7.6, sigma=1.3, size=n_samples)
        + (annual_income - 50000) * 0.05,
        0, None,
    ).round(-1)

    purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "major_purchase",
         "medical", "business", "other"],
        size=n_samples,
        p=[0.34, 0.15, 0.16, 0.10, 0.13, 0.12],
    )

    # ---- Engineered ground-truth drivers (used ONLY to build the label,
    # mirrors what a real underwriter / scorecard would weigh) ----------
    monthly_income = annual_income / 12
    dti = np.where(monthly_income > 0,
                    (monthly_debt_payments + loan_amount / loan_term_months) / monthly_income,
                    1.5)

    # Linear risk score (logit space) -- higher = safer
    logit = (
        2.1
        - 5.4 * dti
        - 0.55 * num_late_payments_2yr
        - 0.85 * num_derogatory_marks
        - 1.5 * credit_utilization
        + 0.045 * credit_history_years
        + 0.00002 * (annual_income - 50000)
        + 0.05 * employment_length_years
        - 0.18 * num_credit_inquiries_2yr
        + np.where(home_ownership == "OWN", 0.35,
                    np.where(home_ownership == "MORTGAGE", 0.15, 0.0))
        + 0.000012 * savings_balance
    )

    noise = rng.normal(0, 0.9, n_samples)  # irreducible randomness
    prob_good = 1 / (1 + np.exp(-(logit + noise)))
    target = rng.binomial(1, prob_good)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "employment_length_years": employment_length_years,
        "home_ownership": home_ownership,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "existing_debt": existing_debt,
        "monthly_debt_payments": monthly_debt_payments,
        "credit_history_years": credit_history_years,
        "num_open_accounts": num_open_accounts,
        "num_credit_inquiries_2yr": num_credit_inquiries_2yr,
        "num_late_payments_2yr": num_late_payments_2yr,
        "num_derogatory_marks": num_derogatory_marks,
        "credit_utilization": credit_utilization,
        "savings_balance": savings_balance,
        "purpose": purpose,
        "target": target,
    })

    return df


if __name__ == "__main__":
    df = generate_credit_dataset()
    out_path = "/home/claude/credit_scoring_model/data/credit_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} rows -> {out_path}")
    print(f"Class balance -> good(1): {df.target.mean():.3f} | bad(0): {1 - df.target.mean():.3f}")
    print(df.describe(include='all').T)
