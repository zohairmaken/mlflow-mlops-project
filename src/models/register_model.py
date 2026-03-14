"""
src/models/register_model.py
----------------------------
Module to query the best performing model from MLflow tracking
and register it in the MLflow Model Registry.
"""

import mlflow
from mlflow.tracking import MlflowClient

def register_best_model(experiment_name: str, metric_name: str = "accuracy", model_name: str = "MLflow_Iris_Classifier"):
    """
    Query the given experiment for the best run based on the given metric,
    then register that model in the MLflow Model Registry.
    
    Args:
        experiment_name: The name of the MLflow experiment.
        metric_name: The metric to use for finding the best run (default: accuracy).
        model_name: The name to register the model under in the Registry.
        
    Returns:
        The registered model version object.
    """
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")
        
    # Search for runs in the experiment, order by the specified metric descending
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric_name} DESC"],
        max_results=1
    )
    
    if not runs:
        raise ValueError(f"No runs found for experiment '{experiment_name}'")
        
    best_run = runs[0]
    best_run_id = best_run.info.run_id
    best_metric_value = best_run.data.metrics.get(metric_name)
    
    print(f"[Registry] Best run ID found: {best_run_id}")
    print(f"[Registry] Best {metric_name}: {best_metric_value}")
    
    # Construct the model URI
    # In Task 5 we logged the models under the artifact path: "models"
    model_uri = f"runs:/{best_run_id}/models"
    
    # Register the model
    print(f"[Registry] Registering model '{model_name}' from URI: {model_uri}...")
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    
    print(f"[Registry] Successfully registered model '{model_name}' version {result.version}")
    
    return result

if __name__ == "__main__":
    import os
    from src.utils.mlflow_setup import EXPERIMENT_NAME
    register_best_model(EXPERIMENT_NAME, "accuracy", "MLflow_Iris_Classifier")
