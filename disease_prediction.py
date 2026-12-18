"""
Disease Prediction from Medical Data
====================================
Binary classification on three UCI datasets:
  - Heart Disease (Cleveland, 303 patients, 13 clinical features)
  - Diabetes (Pima Indians, 768 patients, 8 features)
  - Breast Cancer (Wisconsin Diagnostic, 569 patients, 30 features)

Models: Logistic Regression, SVM (RBF), Random Forest, XGBoost.

Run:  python disease_prediction.py
Outputs go to ./outputs (metrics CSV, ROC curves, confusion matrices,
feature importances, saved best models).
"""
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, ConfusionMatrixDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------
def load_heart():
    df = pd.read_csv(DATA / "heart.csv")
    return df.drop(columns="target"), df["target"], "target: 1 = class labelled 1 in source file"


def load_diabetes():
    df = pd.read_csv(DATA / "diabetes.csv")
    # In the Pima data, physiologically impossible zeros encode missing values.
    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)
    return df.drop(columns="Outcome"), df["Outcome"], "Outcome: 1 = diabetic"


def load_breast_cancer_data():
    bc = load_breast_cancer(as_frame=True)
    # sklearn encodes 0 = malignant, 1 = benign. Flip so 1 = malignant (positive class
    # = the disease), which makes recall/precision clinically meaningful.
    y = 1 - bc.target
    return bc.data, y, "target: 1 = malignant"


DATASETS = {
    "Heart Disease": load_heart,
    "Diabetes": load_diabetes,
    "Breast Cancer": load_breast_cancer_data,
}


# --------------------------------------------------------------------------
# 2. Models and hyperparameter grids
#    Every model sits in a Pipeline so imputation / scaling are fit on the
#    training folds only (no leakage into validation or test data).
# --------------------------------------------------------------------------
def build_models(pos_weight):
    prep_scaled = lambda: [("imp", SimpleImputer(strategy="median")),
                           ("scale", StandardScaler())]
    prep_trees = lambda: [("imp", SimpleImputer(strategy="median"))]

    return {
        "Logistic Regression": (
            Pipeline(prep_scaled() + [("clf", LogisticRegression(max_iter=5000, random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
        ),
        "SVM": (
            Pipeline(prep_scaled() + [("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
            {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1],
             "clf__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            Pipeline(prep_trees() + [("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 5, 10],
             "clf__min_samples_leaf": [1, 3]},
        ),
        "XGBoost": (
            Pipeline(prep_trees() + [("clf", XGBClassifier(
                eval_metric="logloss", random_state=SEED, n_jobs=-1,
                scale_pos_weight=pos_weight))]),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [2, 3, 5],
             "clf__learning_rate": [0.03, 0.1], "clf__subsample": [0.8, 1.0]},
        ),
    }


# --------------------------------------------------------------------------
# 3. Train / evaluate
# --------------------------------------------------------------------------
def evaluate(name, X, y, note):
    print(f"\n=== {name} ({X.shape[0]} patients, {X.shape[1]} features) | {note}")
    print("class balance:", y.value_counts().sort_index().to_dict())

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()

    rows, fitted, roc_data = [], {}, {}
    for mname, (pipe, grid) in build_models(pos_weight).items():
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        proba = best.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "Dataset": name, "Model": mname,
            "CV ROC-AUC": gs.best_score_,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "Test ROC-AUC": roc_auc_score(y_te, proba),
            "Best params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
        })
        fitted[mname] = best
        roc_data[mname] = roc_curve(y_te, proba)
        r = rows[-1]
        print(f"  {mname:<20} CV-AUC {r['CV ROC-AUC']:.3f} | acc {r['Accuracy']:.3f} "
              f"rec {r['Recall']:.3f} f1 {r['F1']:.3f} test-AUC {r['Test ROC-AUC']:.3f}")

    res = pd.DataFrame(rows)
    slug = name.lower().replace(" ", "_")

    # ROC curves
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for mname, (fpr, tpr, _) in roc_data.items():
        auc = res.loc[res.Model == mname, "Test ROC-AUC"].iloc[0]
        ax.plot(fpr, tpr, lw=2, label=f"{mname} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"{name}: ROC curves (held-out test set)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / f"roc_{slug}.png", dpi=150); plt.close(fig)

    # Best model by CV ROC-AUC (selected without touching the test set)
    best_name = res.sort_values("CV ROC-AUC", ascending=False).iloc[0]["Model"]
    best_model = fitted[best_name]
    joblib.dump({"model": best_model, "features": list(X.columns), "note": note},
                OUT / f"best_model_{slug}.joblib")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(best_model, X_te, y_te, ax=ax,
                                          cmap="Blues", colorbar=False)
    ax.set_title(f"{name}: {best_name}")
    fig.tight_layout(); fig.savefig(OUT / f"confusion_{slug}.png", dpi=150); plt.close(fig)

    # Feature importance from the best tree ensemble
    tree_name = max(["Random Forest", "XGBoost"],
                    key=lambda m: res.loc[res.Model == m, "CV ROC-AUC"].iloc[0])
    imp = pd.Series(fitted[tree_name].named_steps["clf"].feature_importances_,
                    index=X.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set(title=f"{name}: top features ({tree_name})", xlabel="Importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / f"importance_{slug}.png", dpi=150); plt.close(fig)

    print(f"  -> best by CV: {best_name}")
    return res, best_name


def main():
    all_res, winners = [], {}
    for name, loader in DATASETS.items():
        X, y, note = loader()
        res, best = evaluate(name, X, y, note)
        all_res.append(res)
        winners[name] = best

    results = pd.concat(all_res, ignore_index=True)
    results.to_csv(OUT / "results.csv", index=False)

    metric_cols = ["CV ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "Test ROC-AUC"]
    with open(OUT / "results.md", "w") as f:
        for name, g in results.groupby("Dataset", sort=False):
            f.write(f"### {name} (best by CV ROC-AUC: {winners[name]})\n\n")
            f.write(g.set_index("Model")[metric_cols].round(3).to_markdown() + "\n\n")
    print("\nSaved results to", OUT)


if __name__ == "__main__":
    main()
