# Credit Scoring Model

Predicts an individual's creditworthiness (good vs. bad credit risk) from
financial history, using Logistic Regression, Decision Tree, and Random
Forest classifiers, with a Streamlit UI for live scoring, model comparison,
and batch CSV scoring.

## Project structure

```
credit_scoring_model/
├── data/
│   └── credit_data.csv          # synthetic 8,000-row applicant dataset
├── src/
│   ├── generate_data.py         # synthetic dataset generator
│   ├── features.py              # feature engineering (ratios, log-scaling, one-hot)
│   ├── train_model.py           # trains + evaluates all 3 models, saves the best
│   └── predict.py               # scores a single applicant, FICO-style 300-850 score
├── app/
│   └── app.py                   # Streamlit UI (3 pages)
├── models/                      # saved model, scaler, metadata (generated)
├── reports/
│   ├── model_comparison.json    # full metrics report (generated)
│   └── figures/                 # ROC curves, confusion matrices, importance plots
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate the dataset (already included, re-run to regenerate)
python3 src/generate_data.py

# 2. Train & evaluate all three models
python3 src/train_model.py

# 3. Launch the UI
streamlit run app/app.py
```

## Dataset

Since no dataset was supplied, `generate_data.py` builds a realistic
8,000-row synthetic dataset with the same fields a real bureau/lender file
would have: income, employment length, home ownership, loan request,
existing debt, credit history length, open accounts, inquiries, late
payments, derogatory marks, utilization, and savings. The target label is
generated from a logistic function over real underwriting drivers (DTI,
delinquency, utilization, history length, etc.) plus random noise, so the
relationships are realistic rather than perfectly separable — meaning the
models have a genuine learning problem rather than a toy one.

**To use real data**, replace `data/credit_data.csv` with a file using the
same column names (see the docstring in `generate_data.py`), or point
`load_raw_data()` in `features.py` at your source. Good public options:
UCI "South German Credit," LendingClub loan data, or the Kaggle "Home
Credit Default Risk" dataset.

## Feature engineering (`features.py`)

| Engineered feature | What it captures |
|---|---|
| `debt_to_income` | (existing monthly debt + new loan payment) / monthly income — the single strongest underwriting signal |
| `loan_to_income`, `existing_debt_to_income` | loan size and debt load relative to earnings |
| `savings_to_loan` | liquidity cushion relative to the loan size |
| `delinquency_score` | weighted combination of late payments + derogatory marks |
| `inquiries_per_account`, `avg_account_age` | credit-seeking behavior and file maturity |
| `log_*` (income, loan, debt, savings) | log-transform to reduce skew/outlier influence on the linear model |
| one-hot `home_ownership`, `purpose` | categorical encoding |

## Models & evaluation (`train_model.py`)

Trains all three on an 80/20 stratified split and reports **Accuracy,
Precision, Recall, F1-score, and ROC-AUC** on the held-out test set, plus
5-fold cross-validated ROC-AUC for stability. Generates:

- ROC curve comparison
- Confusion matrix per model
- Logistic Regression standardized coefficients (signed — shows what
  raises/lowers approval odds)
- Decision Tree structure (top 3 levels) + feature importance
- Random Forest feature importance

The model with the best test-set ROC-AUC is auto-selected and saved as the
"active" model the app uses; all three are saved individually too.

### Most recent run

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.706 | 0.719 | 0.778 | 0.747 | **0.781** |
| Decision Tree | 0.684 | 0.681 | 0.820 | 0.744 | 0.745 |
| Random Forest | 0.713 | 0.717 | 0.802 | 0.757 | 0.775 |

Re-running `train_model.py` regenerates `reports/model_comparison.json`
with fresh numbers (same seed, so results are reproducible).

## UI (`app/app.py`, Streamlit)

Three pages:

1. **Score an Applicant** — a form for all applicant fields → an instant
   FICO-style 300-850 score, risk tier (Poor/Fair/Good/Very Good/
   Excellent), approve/decline decision, and a chart of the top factors
   pushing the score up or down.
2. **Model Performance** — metrics table, cross-validation table, ROC
   curves, confusion matrices, and coefficient/importance charts for all
   three models.
3. **Batch Scoring** — upload a CSV of applicants, get a scored CSV back
   (probability, score, tier, decision) with a download button.

## Extending this project

- Swap in a real dataset (see Dataset section above) — no other code
  changes required if column names match.
- Add SHAP for proper per-prediction explanations (the included
  `top_factors()` is a fast linear/importance-based approximation, not a
  full SHAP value).
- Add `XGBoost`/`LightGBM` as a fourth candidate model in `train_model.py`.
- Add fairness checks (e.g. demographic parity) if protected attributes
  are present in real data — important for compliance in real lending use.
- Persist scored applicants to a database for an audit trail.
