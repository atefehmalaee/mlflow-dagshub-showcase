#%%
"""
01_first_experiment.py
----------------------
Train Logistic Regression on an imbalanced dataset and track with MLflow.
"""

import mlflow
import mlflow.sklearn
from src.data_utils import get_classification_data
from src.train_utils import get_classification_models
from src.eval_utils import evaluate_classification


def main():
    # Step 1: Load dataset
    X_train, X_test, y_train, y_test = get_classification_data()

    # Step 2: Select model
    models = get_classification_models()
    model = models["Logistic Regression"]

    # Step 3: Train
    model.fit(X_train, y_train)

    # Step 4: Evaluate
    report = evaluate_classification(model, X_test, y_test)

    # Step 5: Track with MLflow
    mlflow.set_experiment("First Experiment")
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    with mlflow.start_run(run_name="LogReg_First_Exp"):
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({
            "accuracy": report["accuracy"],
            "recall_class_0": report["0"]["recall"],
            "recall_class_1": report["1"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"]
        })
        mlflow.sklearn.log_model(model, "log_reg_model")

    print("Experiment completed. Check MLflow UI for results.")


if __name__ == "__main__":
    main()
