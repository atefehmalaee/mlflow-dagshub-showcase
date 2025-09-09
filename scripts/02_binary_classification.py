#%%
"""
02_binary_classification.py
---------------------------
Compare Logistic Regression, Random Forest, and XGBoost on an imbalanced dataset.
Demonstrates class imbalance handling with SMOTETomek.
"""

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from imblearn.combine import SMOTETomek
from src.data_utils import get_classification_data
from src.train_utils import get_classification_models
from src.eval_utils import evaluate_classification


def main():
    # Step 1: Load dataset
    X_train, X_test, y_train, y_test = get_classification_data()

    # Step 2: Resample with SMOTETomek for imbalance handling
    smt = SMOTETomek(random_state=42)
    X_train_res, y_train_res = smt.fit_resample(X_train, y_train)

    # Step 3: Models
    models = get_classification_models()
    all_models = {
        "Logistic Regression": (models["Logistic Regression"], (X_train, y_train)),
        "Random Forest": (models["Random Forest"], (X_train, y_train)),
        "XGBoost": (models["XGBoost Classifier"], (X_train, y_train)),
        "XGBoost + SMOTE": (models["XGBoost Classifier"], (X_train_res, y_train_res)),
    }

    # Step 4: Track experiments
    mlflow.set_experiment("Binary Classification")
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    for name, (model, (Xtr, ytr)) in all_models.items():
        model.fit(Xtr, ytr)
        report = evaluate_classification(model, X_test, y_test)

        with mlflow.start_run(run_name=name):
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

    print("All experiments completed. Compare results in MLflow UI.")


if __name__ == "__main__":
    main()
