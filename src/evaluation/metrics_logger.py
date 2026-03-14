"""
src/evaluation/metrics_logger.py
-------------------------------
Metric calculation and MLflow logging module.

Calculates standard classification metrics (Accuracy, F1, Precision, Recall)
and logs them to the active MLflow run.
"""

import mlflow
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import numpy as np


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate classification metrics.

    Returns
    -------
    dict
        Dictionary containing accuracy, f1, precision, and recall.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred, average="weighted"),
        "precision": precision_score(y_true, y_pred, average="weighted"),
        "recall": recall_score(y_true, y_pred, average="weighted"),
    }
    return metrics


def log_metrics_to_mlflow(metrics: dict):
    """
    Log a dictionary of metrics to the active MLflow run.

    Parameters
    ----------
    metrics : dict
        Metrics to log.
    """
    for name, value in metrics.items():
        mlflow.log_metric(name, value)
    print(f"[MLflow] Logged metrics: {list(metrics.keys())}")


def log_params_to_mlflow(params: dict):
    """
    Log a dictionary of parameters to the active MLflow run.

    Parameters
    ----------
    params : dict
        Parameters to log.
    """
    for name, value in params.items():
        mlflow.log_param(name, value)
    print(f"[MLflow] Logged parameters: {list(params.keys())}")
