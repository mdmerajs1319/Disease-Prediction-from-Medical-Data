# Disease Prediction from Medical Data

Binary classification of disease presence from structured patient data, comparing four algorithms on three UCI datasets.

| Dataset | Patients | Features | Positive class |
|---|---|---|---|
| Heart Disease (Cleveland) | 303 | 13 (age, sex, chest pain type, resting BP, cholesterol, max heart rate, ST depression, ...) | label 1 in source file |
| Diabetes (Pima Indians) | 768 | 8 (glucose, BMI, insulin, age, pregnancies, ...) | diabetic |
| Breast Cancer (Wisconsin Diagnostic) | 569 | 30 (cell-nucleus measurements) | malignant |

Models: Logistic Regression, SVM (RBF kernel), Random Forest, XGBoost.

## Run

```bash
pip install scikit-learn xgboost pandas matplotlib joblib tabulate
python disease_prediction.py      # ~1 minute
```

`data/heart.csv` and `data/diabetes.csv` are included. Breast Cancer is loaded from scikit-learn's bundled copy of the UCI WDBC data.

## Method

1. **Split:** stratified 80/20 train/test, fixed seed.
2. **Preprocessing inside a Pipeline** (so nothing leaks from validation/test folds): median imputation, plus standard scaling for Logistic Regression and SVM. In the Diabetes data, zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are physiologically impossible and are treated as missing.
3. **Tuning:** `GridSearchCV`, 5-fold stratified CV, scored on ROC-AUC, on the training set only.
4. **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC on the untouched test set. The "best model" per dataset is chosen by cross-validated AUC, not by test score.
5. **Class imbalance:** `class_weight` is tuned for LR/SVM and `scale_pos_weight` is set for XGBoost.

## Results (held-out test set)

| Dataset | Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Heart | Logistic Regression | 0.787 | 0.909 | 0.822 | 0.880 |
| Heart | SVM | 0.787 | 0.909 | 0.822 | 0.879 |
| Heart | Random Forest | 0.820 | 0.970 | 0.853 | 0.905 |
| Heart | XGBoost | 0.820 | 0.909 | 0.845 | 0.906 |
| Diabetes | Logistic Regression | 0.708 | 0.667 | 0.615 | 0.810 |
| Diabetes | SVM | 0.708 | 0.500 | 0.545 | 0.810 |
| Diabetes | Random Forest | 0.734 | 0.519 | 0.577 | 0.811 |
| Diabetes | XGBoost | 0.760 | 0.759 | 0.689 | 0.818 |
| Breast Cancer | Logistic Regression | 0.965 | 0.929 | 0.951 | 0.996 |
| Breast Cancer | SVM | 0.982 | 0.952 | 0.976 | 0.997 |
| Breast Cancer | Random Forest | 0.965 | 0.905 | 0.950 | 0.995 |
| Breast Cancer | XGBoost | 0.974 | 0.929 | 0.963 | 0.991 |

Full tables including cross-validated AUC and best hyperparameters: `outputs/results.md`, `outputs/results.csv`.

## Takeaways

- **Breast Cancer** is nearly separable; all four models reach ~0.99+ AUC, so model choice barely matters.
- **Heart Disease:** tree ensembles edge out the linear/kernel models on the test set, but cross-validated AUC is within 0.005 across all four.
- **Diabetes** is the hardest (AUC about 0.81-0.82). Accuracy alone is misleading here: SVM and Random Forest miss about half of diabetic patients at the default 0.5 threshold. For screening, lower the threshold to trade precision for recall.
- Differences between models are mostly within noise: the test sets are small (61, 154 and 114 patients), so one or two patients move accuracy by 1-3 points.

## Caveats

- This is a learning/benchmark exercise, **not a clinical tool**. Datasets are small, single-source, and not validated across populations.
- The Heart CSV is a public GitHub mirror of the UCI Cleveland data (UCI's server was not reachable when this was built). Mirrors of this file are known to differ from the original in label coding and a few rows, so treat the exact numbers as indicative. Swap in the original from the UCI repository if you need strict fidelity.
- Hyperparameter search is deliberately small for speed.

## Outputs

`outputs/` contains ROC curves, confusion matrices (best model), top-10 feature importances, metrics tables, and the best fitted model per dataset (`best_model_*.joblib`, which stores the model and feature names):

```python
import joblib, pandas as pd
bundle = joblib.load("outputs/best_model_diabetes.joblib")
patient = pd.DataFrame([[2, 140, 70, 25, 100, 32.0, 0.5, 40]], columns=bundle["features"])
print(bundle["model"].predict_proba(patient)[0, 1])   # probability of disease
```
