"""
mlflow_setup.py
---------------
MLflow experiment initialization module for the MLflow MLOps Project.

Provides a reusable function to create/set an MLflow experiment and
start a tracked run, returning the active run object.
"""

import mlflow
import os

# Use a clean relative SQLite URI. The working directory MUST be the project root
# when executing MLflow commands or notebooks.
TRACKING_URI = "sqlite:///mlflow.db"
mlflow.set_tracking_uri(TRACKING_URI)

EXPERIMENT_NAME = "MLflow_Iris_Experiment"


def init_experiment(experiment_name: str = EXPERIMENT_NAME) -> mlflow.ActiveRun:
    """
    Initialize an MLflow experiment and start a new run.

    Parameters
    ----------
    experiment_name : str
        Name of the MLflow experiment to create or reuse.
        Defaults to 'MLflow_Iris_Experiment'.

    Returns
    -------
    mlflow.ActiveRun
        The active MLflow run context manager object.

    Example
    -------
    >>> run = init_experiment()
    >>> print(run.info.run_id)
    """
    # Set (or create) the experiment
    mlflow.set_experiment(experiment_name)

    # Start a new run — caller is responsible for ending it
    run = mlflow.start_run()

    print(f"[MLflow] Experiment : {experiment_name}")
    print(f"[MLflow] Run ID     : {run.info.run_id}")

    return run


# ── Allow direct execution for quick verification ────────────────────────────
if __name__ == "__main__":
    run = init_experiment()
    # End the run cleanly when running standalone
    mlflow.end_run()
    print("[MLflow] Run ended successfully.")
