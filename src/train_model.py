"""
train_model.py
----------------
Trains and compares three classifiers for credit scoring:
  1. Logistic Regression  (interpretable baseline; coefficients = a real scorecard)
  2. Decision Tree         (fully interpretable rules)
  3. Random Forest         (typically the strongest performer)

Evaluates every model on Accuracy, Precision, Recall, F1, and ROC-AUC,
plus confusion matrices and ROC curves, then saves the best model
(by ROC-AUC) plus its scaler and feature list to /models for the app
to load.

Run:  python3 src/train_model.py
"""

import json
import sys
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)

sys.path.append(os.path.dirname(__file__))
from features import load_raw_data, engineer_features, get_feature_columns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "model_comparison.json")

RANDOM_SEED = 42


def evaluate(name, model, X_test, y_test, needs_scaling, scaler, results, probs_store):
    X_eval = scaler.transform(X_test) if needs_scaling else X_test
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    results[name] = metrics
    probs_store[name] = y_prob

    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        print(f"  {k:>10}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Bad Risk (0)", "Good Risk (1)"]))

    cm = confusion_matrix(y_test, y_pred)
    return cm, y_pred


def plot_confusion_matrix(cm, name, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Bad (0)", "Good (1)"])
    ax.set_yticklabels(["Bad (0)", "Good (1)"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roc_curves(y_test, probs_store, results, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for name, probs in probs_store.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_feature_importance(model, feature_names, path, title):
    importances = model.feature_importances_
    idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(range(len(idx)), importances[idx], color="#3a6ea5")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_lr_coefficients(model, feature_names, path):
    coefs = model.coef_[0]
    idx = np.argsort(np.abs(coefs))[-15:]
    colors = ["#c1554b" if coefs[i] < 0 else "#4c9a75" for i in idx]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(range(len(idx)), coefs[idx], color=colors)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_xlabel("Coefficient (standardized)")
    ax.set_title("Logistic Regression — Top Coefficients\n(green = raises good-risk odds, red = lowers it)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    print("Loading data...")
    raw = load_raw_data(DATA_PATH)
    df = engineer_features(raw)
    feature_cols = get_feature_columns(df)

    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    results = {}
    probs_store = {}
    models = {}

    # ---------------- Logistic Regression -----------------------------
    log_reg = LogisticRegression(max_iter=2000, C=0.8, random_state=RANDOM_SEED)
    log_reg.fit(X_train_scaled, y_train)
    cm, _ = evaluate("Logistic Regression", log_reg, X_test, y_test, True, scaler, results, probs_store)
    plot_confusion_matrix(cm, "Logistic Regression", os.path.join(FIG_DIR, "cm_logreg.png"))
    plot_lr_coefficients(log_reg, feature_cols, os.path.join(FIG_DIR, "logreg_coefficients.png"))
    models["Logistic Regression"] = log_reg

    # ---------------- Decision Tree -------------------------------------
    dtree = DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=40, random_state=RANDOM_SEED
    )
    dtree.fit(X_train, y_train)
    cm, _ = evaluate("Decision Tree", dtree, X_test, y_test, False, scaler, results, probs_store)
    plot_confusion_matrix(cm, "Decision Tree", os.path.join(FIG_DIR, "cm_dtree.png"))
    plot_feature_importance(dtree, feature_cols, os.path.join(FIG_DIR, "dtree_importance.png"),
                             "Decision Tree — Feature Importance")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(dtree, max_depth=3, feature_names=feature_cols, class_names=["Bad", "Good"],
              filled=True, fontsize=8, ax=ax)
    fig.savefig(os.path.join(FIG_DIR, "dtree_structure.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    models["Decision Tree"] = dtree

    # ---------------- Random Forest --------------------------------------
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=5,
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    cm, _ = evaluate("Random Forest", rf, X_test, y_test, False, scaler, results, probs_store)
    plot_confusion_matrix(cm, "Random Forest", os.path.join(FIG_DIR, "cm_rf.png"))
    plot_feature_importance(rf, feature_cols, os.path.join(FIG_DIR, "rf_importance.png"),
                             "Random Forest — Feature Importance")
    models["Random Forest"] = rf

    # ---------------- 5-fold cross-validation (ROC-AUC) on training set --
    print("\nRunning 5-fold cross-validation (ROC-AUC)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_results = {}
    cv_results["Logistic Regression"] = cross_val_score(
        log_reg, scaler.transform(X), y, cv=cv, scoring="roc_auc"
    ).tolist()
    cv_results["Decision Tree"] = cross_val_score(dtree, X, y, cv=cv, scoring="roc_auc").tolist()
    cv_results["Random Forest"] = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc").tolist()
    for name, scores in cv_results.items():
        print(f"  {name:>22}: AUC mean={np.mean(scores):.4f} std={np.std(scores):.4f}")

    # ---------------- ROC comparison plot --------------------------------
    plot_roc_curves(y_test, probs_store, results, os.path.join(FIG_DIR, "roc_comparison.png"))

    # ---------------- Pick + save best model ------------------------------
    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_model = models[best_name]
    needs_scaling = best_name == "Logistic Regression"

    print(f"\nBest model by ROC-AUC: {best_name} (AUC={results[best_name]['roc_auc']:.4f})")

    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump({
        "feature_columns": feature_cols,
        "best_model_name": best_name,
        "needs_scaling": needs_scaling,
    }, os.path.join(MODELS_DIR, "metadata.joblib"))

    # also persist every model for the "compare models" view in the app
    for name, m in models.items():
        fname = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(m, os.path.join(MODELS_DIR, fname))

    report = {
        "test_set_metrics": results,
        "cross_validation_roc_auc": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v}
            for k, v in cv_results.items()
        },
        "best_model": best_name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "class_balance": {"good_1": float(y.mean()), "bad_0": float(1 - y.mean())},
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved metrics report -> {REPORT_PATH}")
    print(f"Saved best model ({best_name}) + scaler + metadata -> {MODELS_DIR}")
    print(f"Saved figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
