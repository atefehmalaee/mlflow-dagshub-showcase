"""
05_regression_experiments.py
----------------------------
Train and compare multiple regression models, and log results with MLflow.
Models:
    - Linear Regression
    - Random Forest Regressor
    - XGBoost Regressor
"""

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from src.data_utils import get_regression_data
from src.train_utils import get_regression_models
from src.eval_utils import evaluate_regression


def main():
    # Step 1: Load dataset
    X_train, X_test, y_train, y_test = get_regression_data()

    # Step 2: Get models
    models = get_regression_models()

    # Step 3: Track experiments
    mlflow.set_experiment("Regression Experiments")
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)

        # Evaluate
        metrics = evaluate_regression(model, X_test, y_test)

        # Log with MLflow
        with mlflow.start_run(run_name=name):
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)

            if "XGBoost" in name:
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")

        print(f"{name} → RMSE: {metrics['rmse']:.3f}, R²: {metrics['r2']:.3f}")

    print("Regression experiments completed. Check MLflow UI for results.")


if __name__ == "__main__":
    main()
