"""
data_utils.py
-------------
Utility functions for generating synthetic datasets for classification,
regression, and clustering tasks. Supports imbalanced datasets.
"""

from sklearn.datasets import make_classification, make_regression, make_blobs
from sklearn.model_selection import train_test_split


def get_classification_data(
    n_samples: int = 1000,
    n_features: int = 10,
    imbalance: bool = True,
    test_size: float = 0.3,
    random_state: int = 42,
):
    """
    Generate a synthetic binary classification dataset.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Total number of features.
        imbalance (bool): If True, creates class imbalance.
        test_size (float): Test set proportion.
        random_state (int): Seed for reproducibility.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    weights = [0.9, 0.1] if imbalance else None
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=2,
        n_redundant=n_features - 2,
        weights=weights,
        flip_y=0,
        random_state=random_state,
    )
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def get_regression_data(
    n_samples: int = 1000,
    n_features: int = 10,
    noise: float = 0.1,
    test_size: float = 0.3,
    random_state: int = 42,
):
    """
    Generate a synthetic regression dataset.
    """
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        random_state=random_state,
    )
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_clustering_data(
    n_samples: int = 1000,
    centers: int = 3,
    test_size: float = 0.3,
    random_state: int = 42,
):
    """
    Generate a synthetic clustering dataset.
    """
    X, y = make_blobs(
        n_samples=n_samples,
        centers=centers,
        random_state=random_state,
    )
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
