"""
src/models/model_logger.py
--------------------------
Centralized module for logging scikit-learn models to MLflow.
"""

import mlflow.sklearn

def log_sklearn_model(model, artifact_path="models", registered_model_name=None):
    """
    Log a scikit-learn model to MLflow.
    
    Args:
        model: The trained scikit-learn model object.
        artifact_path: The directory path within the MLflow run to store the model.
        registered_model_name: Optional name for Model Registry.
    """
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path=artifact_path,
        registered_model_name=registered_model_name
    )
    print(f"[Model] Logged model to artifact path: '{artifact_path}'")
