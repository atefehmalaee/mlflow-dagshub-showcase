#%%
"""
03_dagshub_tracking.py
----------------------
Log experiments to DagsHub (MLflow backend).
"""

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import dagshub
from src.data_utils import get_classification_data
from src.train_utils import get_classification_models
from src.eval_utils import evaluate_classification


def main():
    # Step 1: Initialize DagsHub repo connection
    dagshub.init(
        repo_owner="your-username",
        repo_name="mlflow-dagshub-showcase",
        mlflow=True
    )

    # Step 2: Data and models
    X_train, X_test, y_train, y_test = get_classification_data()
    models = get_classification_models()

    # Step 3: Track experiments
    mlflow.set_experiment("DagsHub Tracking")

    for name, model in models.items():
        model.fit(X_train, y_train)
        report = evaluate_classification(model, X_test, y_test)

        with mlflow.start_run(run_name=f"{name}_dagshub"):
            mlflow.log_params(model.get_params())
            mlflow.log_metrics({
                "accuracy": report["accuracy"],
                "recall_class_0": report["0"]["recall"],
                "recall_class_1": report["1"]["recall"],
                "f1_macro": report["macro avg"]["f1-score"]
            })
            if "XGBoost" in name:
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")

    print("Experiments logged to DagsHub. Check your repo’s MLflow tab.")


if __name__ == "__main__":
    main()
