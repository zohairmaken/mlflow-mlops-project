"""
src/data/load_dataset.py
------------------------
Dataset loading and splitting module for the MLflow MLOps Project.

Loads the Iris dataset from scikit-learn and returns an 80/20
train/test split, ready for model training and evaluation.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np


# Feature and target names for reference
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_NAMES  = ["setosa", "versicolor", "virginica"]


def load_and_split(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Load the Iris dataset and split into train/test sets.

    Parameters
    ----------
    test_size : float
        Fraction of samples reserved for testing. Default is 0.2 (20%).
    random_state : int
        Seed for reproducibility. Default is 42.

    Returns
    -------
    tuple : (X_train, X_test, y_train, y_test, feature_names, target_names)
        X_train  : np.ndarray, shape (n_train, 4)
        X_test   : np.ndarray, shape (n_test, 4)
        y_train  : np.ndarray, shape (n_train,)
        y_test   : np.ndarray, shape (n_test,)
        feature_names : list[str]
        target_names  : list[str]

    Example
    -------
    >>> X_train, X_test, y_train, y_test, feat, tgt = load_and_split()
    >>> print(X_train.shape, X_test.shape)
    (120, 4) (30, 4)
    """
    iris = load_iris()

    X: np.ndarray = iris.data
    y: np.ndarray = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,          # keep class proportions balanced
    )

    print("[Dataset] Iris dataset loaded successfully.")
    print(f"[Dataset] Total samples  : {len(X)}")
    print(f"[Dataset] Training set   : {X_train.shape[0]} samples ({int((1-test_size)*100)}%)")
    print(f"[Dataset] Test set       : {X_test.shape[0]} samples ({int(test_size*100)}%)")
    print(f"[Dataset] Features       : {FEATURE_NAMES}")
    print(f"[Dataset] Target classes : {TARGET_NAMES}")

    return X_train, X_test, y_train, y_test, FEATURE_NAMES, TARGET_NAMES


def to_dataframe(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """
    Convert numpy arrays to a labelled pandas DataFrame for exploration.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target labels.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature columns and a 'target' column.
    """
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["target"] = y
    return df


# ── Standalone verification ───────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feat, tgt = load_and_split()
    df = to_dataframe(X_train, y_train)
    print("\nFirst 5 rows of training data:")
    print(df.head())
