#%%
"""
04_model_management.py
----------------------
Demonstrates MLflow model registry, versioning, and promotion.
"""

import mlflow
import mlflow.xgboost
from src.data_utils import get_classification_data
from src.train_utils import get_classification_models
from src.eval_utils import evaluate_classification


def main():
    mlflow.set_experiment("Model Management")
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    # Step 1: Train and log a model
    X_train, X_test, y_train, y_test = get_classification_data()
    model = get_classification_models()["XGBoost Classifier"]
    model.fit(X_train, y_train)
    report = evaluate_classification(model, X_test, y_test)

    with mlflow.start_run(run_name="XGB_for_registry") as run:
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({"accuracy": report["accuracy"]})
        mlflow.xgboost.log_model(model, "model")
        run_id = run.info.run_id

    print(f"Model logged under run ID: {run_id}")

    # Step 2: Register model
    model_name = "XGB-Smote"
    model_uri = f"runs:/{run_id}/model"
    mlflow.register_model(model_uri, model_name)

    # Step 3: Load model from registry
    model_version = 1
    loaded_model = mlflow.xgboost.load_model(f"models:/{model_name}/{model_version}")
    preds = loaded_model.predict(X_test[:5])
    print("Sample predictions:", preds)

    # Step 4: Promote to production
    client = mlflow.MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=model_version,
        stage="Production"
    )

    print(f"Model {model_name} v{model_version} promoted to Production.")


if __name__ == "__main__":
    main()
