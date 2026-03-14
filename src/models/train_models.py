"""
src/models/train_models.py
--------------------------
Model training module for the MLflow MLOps Project.

Trains classifiers on the Iris dataset. For Task 3 & 4, it trains
Logistic Regression and Random Forest in separate MLflow runs,
logs specific parameters, metrics, and visual artifacts (plots).
"""

import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import os

# Import custom evaluation and visualization utilities
from src.evaluation.metrics_logger import calculate_metrics, log_metrics_to_mlflow, log_params_to_mlflow
from src.visualization.plot_generator import plot_confusion_matrix, plot_model_performance
from src.models.model_logger import log_sklearn_model

# ── Default hyper-parameters ─────────────────────────────────────────────────

LR_PARAMS: dict = {
    "C": 1.0,
    "max_iter": 200,
    "random_state": 42,
    "solver": "lbfgs",
}

RF_PARAMS: dict = {
    "n_estimators": 100,
    "max_depth": 4,
    "random_state": 42,
}

# ── Paths ──────────────────────────────────────────────────────────────────

# Ensure plots are stored at the project root regardless of where the script is called from
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PLOTS_DIR = os.path.join(BASE_DIR, "artifacts", "plots")

def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_names: list,
    params: dict = None,
) -> dict:
    """
    Train a Logistic Regression classifier in its own MLflow run.
    Logs parameters, metrics, and confusion matrix artifact.
    """
    p = {**LR_PARAMS, **(params or {})}
    
    with mlflow.start_run(run_name="Logistic_Regression_Run") as run:
        model = LogisticRegression(**p)
        model.fit(X_train, y_train)
        
        # Log parameters
        log_params_to_mlflow(p)
        
        # Predict and calculate metrics
        y_pred = model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        
        # Log metrics
        log_metrics_to_mlflow(metrics)
        
        # Task 4: Generate and log Confusion Matrix
        cm_path = os.path.join(PLOTS_DIR, "lr_confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred, target_names, 
                             "LR Confusion Matrix", cm_path)
        mlflow.log_artifact(cm_path)
        
        # Log model (Task 5)
        log_sklearn_model(model, artifact_path="models")
        
        print(f"[LR] trained and logged. Run ID: {run.info.run_id}")
        
        return {
            "model": model,
            "predictions": y_pred,
            "metrics": metrics,
            "run_id": run.info.run_id
        }


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_names: list,
    params: dict = None,
) -> dict:
    """
    Train a Random Forest classifier in its own MLflow run.
    Logs parameters, metrics, and confusion matrix artifact.
    """
    p = {**RF_PARAMS, **(params or {})}
    
    with mlflow.start_run(run_name="Random_Forest_Run") as run:
        model = RandomForestClassifier(**p)
        model.fit(X_train, y_train)
        
        # Log parameters
        log_params_to_mlflow(p)
        
        # Predict and calculate metrics
        y_pred = model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        
        # Log metrics
        log_metrics_to_mlflow(metrics)
        
        # Task 4: Generate and log Confusion Matrix
        cm_path = os.path.join(PLOTS_DIR, "rf_confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred, target_names, 
                             "RF Confusion Matrix", cm_path)
        mlflow.log_artifact(cm_path)
        
        # Log model (Task 5)
        log_sklearn_model(model, artifact_path="models")
        
        print(f"[RF] trained and logged. Run ID: {run.info.run_id}")
        
        return {
            "model": model,
            "predictions": y_pred,
            "metrics": metrics,
            "run_id": run.info.run_id
        }


def train_task4_experiment(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    target_names: list,
    experiment_name: str = "MLflow_Iris_Experiment",
) -> dict:
    """
    Execute Tasks 3 & 4: individual runs and artifact logging.
    """
    mlflow.set_experiment(experiment_name)
    
    print("\n[Task 4] Starting individual model runs with artifact logging...")
    
    lr_results = train_logistic_regression(X_train, y_train, X_test, y_test, target_names)
    rf_results = train_random_forest(X_train, y_train, X_test, y_test, target_names)
    
    # Task 4: Generate and log Model Comparison Plot
    comparison_path = os.path.join(PLOTS_DIR, "model_comparison.png")
    plot_model_performance([lr_results["metrics"], rf_results["metrics"]], 
                          ["Logistic Regression", "Random Forest"], 
                          comparison_path)
    
    # Log comparison plot to both or a separate parent run? 
    # For simplicity, we'll log it to both runs as it's a small file.
    with mlflow.start_run(run_id=lr_results["run_id"]):
        mlflow.log_artifact(comparison_path)
    with mlflow.start_run(run_id=rf_results["run_id"]):
        mlflow.log_artifact(comparison_path)
    
    return {
        "lr": lr_results,
        "rf": rf_results
    }


# ── Standalone verification ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    # Add project root to path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.data.load_dataset import load_and_split

    X_train, X_test, y_train, y_test, _, target_names = load_and_split()
    results = train_task4_experiment(X_train, X_test, y_train, y_test, target_names)
    print("\nTask 4 Results Summary:")
    print(f"LR Run ID: {results['lr']['run_id']} | Metrics Logged | Confusion Matrix Artifact Logged")
    print(f"RF Run ID: {results['rf']['run_id']} | Metrics Logged | Confusion Matrix Artifact Logged")
    print(f"Comparison plot logged to both runs.")
