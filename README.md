# ChurnPulse Enterprise — Customer Churn Prediction & Evaluation Suite

End-to-end Scikit-learn machine learning pipeline comparing **Logistic Regression**, **Random Forest**, and **Gradient Boosting** with `ColumnTransformer` preprocessing, 5-fold Stratified Cross-Validation, test-set precision/recall/F1/ROC-AUC benchmarking, and ROC curve visualization.

## Features
- Reproducible preprocessing (`StandardScaler` + `OneHotEncoder`) inside leak-free `Pipeline` objects.
- 5-fold **StratifiedKFold** cross-validation + hold-out test evaluation.
- Automated `reports/model_metrics.json` summary and `reports/roc_comparison.png` chart.

## Quickstart
```bash
python src/train_and_evaluate.py
```

## Tech Stack
- **Python 3.10+**, **Scikit-learn**, **Pandas**, **NumPy**, **Matplotlib**
