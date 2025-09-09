"""
eval_utils.py
-------------
Evaluation utilities for classification and regression models.
"""

from sklearn.metrics import classification_report, mean_squared_error, r2_score
import numpy as np


def evaluate_classification(model, X_test, y_test, as_dict: bool = True):
    """
    Evaluate classification performance using precision, recall, F1.

    Args:
        model: Trained classification model.
        X_test: Features of test set.
        y_test: True labels.
        as_dict (bool): Return dict instead of string.

    Returns:
        dict or str: Classification report.
    """
    y_pred = model.predict(X_test)
    if as_dict:
        return classification_report(y_test, y_pred, output_dict=True)
    return classification_report(y_test, y_pred)


def evaluate_regression(model, X_test, y_test):
    """
    Evaluate regression performance using RMSE and R2.

    Args:
        model: Trained regression model.
        X_test: Features of test set.
        y_test: True targets.

    Returns:
        dict: {"rmse": float, "r2": float}
    """
    y_pred = model.predict(X_test)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }
