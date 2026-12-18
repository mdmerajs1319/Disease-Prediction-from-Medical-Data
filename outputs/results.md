### Heart Disease (best by CV ROC-AUC: Random Forest)

| Model               |   CV ROC-AUC |   Accuracy |   Precision |   Recall |    F1 |   Test ROC-AUC |
|:--------------------|-------------:|-----------:|------------:|---------:|------:|---------------:|
| Logistic Regression |        0.893 |      0.787 |       0.75  |    0.909 | 0.822 |          0.88  |
| SVM                 |        0.893 |      0.787 |       0.75  |    0.909 | 0.822 |          0.879 |
| Random Forest       |        0.898 |      0.82  |       0.762 |    0.97  | 0.853 |          0.906 |
| XGBoost             |        0.893 |      0.82  |       0.789 |    0.909 | 0.845 |          0.906 |

### Diabetes (best by CV ROC-AUC: SVM)

| Model               |   CV ROC-AUC |   Accuracy |   Precision |   Recall |    F1 |   Test ROC-AUC |
|:--------------------|-------------:|-----------:|------------:|---------:|------:|---------------:|
| Logistic Regression |        0.845 |      0.708 |       0.571 |    0.667 | 0.615 |          0.81  |
| SVM                 |        0.849 |      0.708 |       0.6   |    0.5   | 0.545 |          0.81  |
| Random Forest       |        0.839 |      0.734 |       0.651 |    0.519 | 0.577 |          0.811 |
| XGBoost             |        0.841 |      0.76  |       0.631 |    0.759 | 0.689 |          0.818 |

### Breast Cancer (best by CV ROC-AUC: Logistic Regression)

| Model               |   CV ROC-AUC |   Accuracy |   Precision |   Recall |    F1 |   Test ROC-AUC |
|:--------------------|-------------:|-----------:|------------:|---------:|------:|---------------:|
| Logistic Regression |        0.996 |      0.965 |       0.975 |    0.929 | 0.951 |          0.996 |
| SVM                 |        0.996 |      0.982 |       1     |    0.952 | 0.976 |          0.997 |
| Random Forest       |        0.989 |      0.965 |       1     |    0.905 | 0.95  |          0.995 |
| XGBoost             |        0.995 |      0.974 |       1     |    0.929 | 0.963 |          0.991 |

