# Model Run Comparison Report



---

## 1. Experiment Description

- **Experiment Name**: `MLflow_Iris_Experiment`
- **Dataset**: Iris (sklearn built-in) — 150 samples, 4 features, 3 classes
- **Split**: 80% training / 20% test
- **Framework**: scikit-learn + MLflow 3+

## 2. Models Evaluated

| # | Model | Key Parameters |
|---|-------|----------------|
| 1 | **Logistic_Regression_Run** | `C=1.0`, `max_iter=200` |
| 2 | **Random_Forest_Run** | `n_estimators=100`, `max_depth=4` |

## 3. Performance Metrics

| Model | Accuracy | F1 Score | Precision | Recall |
|-------|----------|----------|-----------|--------|
| **Logistic_Regression_Run** | 0.9667 | 0.9666 | 0.9697 | 0.9667 |
| **Random_Forest_Run** | 0.9667 | 0.9666 | 0.9697 | 0.9667 |

## 4. Best Performing Model

**Winner: `Logistic_Regression_Run`**

- **Determining Metric**: Accuracy = `0.9667`
- **Run ID**: `1b402b2452294df8aa46d76f92fc04d7`

### Why Accuracy?
Accuracy provides the most direct measure of overall classification performance on a balanced dataset like Iris. It gives equal weight to all classes, making it the primary selection criterion.

## 5. Summary

Both models performed well. The best-performing model was selected by highest accuracy on the held-out test set and is registered in the MLflow Model Registry as **`MLflow_Iris_Classifier`**.