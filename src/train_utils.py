"""
train_utils.py
--------------
Provides ready-to-use ML models for classification and regression tasks.
"""

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor


def get_classification_models():
    """
    Return a dictionary of classification models.
    """
    return {
        "Logistic Regression": LogisticRegression(C=1, solver="liblinear"),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42),
        "XGBoost Classifier": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
    }


def get_regression_models():
    """
    Return a dictionary of regression models.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        "XGBoost Regressor": XGBRegressor(objective="reg:squarederror", n_estimators=100, random_state=42),
    }
