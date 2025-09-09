# MLflow + DagsHub Showcase  

This repository demonstrates **end-to-end experiment tracking and model lifecycle management** using [MLflow](https://mlflow.org/) and [DagsHub](https://dagshub.com/).  

The project is designed as a **portfolio-ready case study**, showing how data scientists and ML engineers can move from simple experiments to **structured MLOps workflows**.  

---

## What This Project Does  

- 🔹 **Generate synthetic datasets** for both classification and regression  
- 🔹 **Train multiple ML models** (Logistic Regression, Random Forest, XGBoost)  
- 🔹 **Handle imbalanced classification** using SMOTETomek resampling  
- 🔹 **Track experiments locally** with MLflow UI  
- 🔹 **Log experiments to DagsHub** for remote collaboration  
- 🔹 **Manage models in the MLflow Model Registry** (versioning, staging, promotion to production)  

This project is not about state-of-the-art accuracy — it’s about showing how to **organize, track, and manage experiments professionally.**  

---

## Project Structure  

```
mlflow-dagshub-showcase/
│
├── scripts/                    # End-to-end runnable experiments
│   ├── 01_first_experiment.py        # Logistic Regression demo
│   ├── 02_binary_classification.py   # Multi-model + imbalance handling
│   ├── 03_dagshub_tracking.py        # Logging to DagsHub
│   ├── 04_model_management.py        # MLflow Model Registry demo
│   └── 05_regression_experiments.py  # Regression workflows
│
├── src/                        # Modular reusable code
│   ├── data_utils.py           # Dataset generation
│   ├── train_utils.py          # Predefined models
│   └── eval_utils.py           # Evaluation metrics
│
├── requirements.txt            # Dependencies
├── README.md                   # Documentation
└── .gitignore
```

---

## Workflows Covered  

1. **First Experiment** → Logistic Regression, logged with MLflow  
2. **Binary Classification** → Compare Logistic Regression, Random Forest, XGBoost; handle imbalance with SMOTETomek  
3. **DagsHub Tracking** → Push experiments and metrics to a DagsHub repository  
4. **Model Management** → Register models in MLflow Model Registry, load by version, promote to Production  
5. **Regression Experiments** → Train and log Linear Regression, Random Forest Regressor, XGBoost Regressor  

---

## Tech Stack  

- **MLflow** → Experiment tracking, model registry  
- **DagsHub** → Hosted MLflow tracking server for collaboration  
- **scikit-learn** → Classic ML models (Logistic Regression, Random Forest, Linear Regression)  
- **XGBoost** → Boosted tree models for classification & regression  
- **imbalanced-learn** → SMOTETomek for handling imbalanced datasets  

---

## Getting Started  

### 1. Clone the repository  
```bash
git clone https://github.com/your-username/mlflow-dagshub-showcase.git
cd mlflow-dagshub-showcase
```

### 2. Create virtual environment & install dependencies  
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start MLflow UI locally  
```bash
mlflow ui --port 5000
```
Now open [http://127.0.0.1:5000](http://127.0.0.1:5000)  

### 4. Run experiments  
```bash
python scripts/01_first_experiment.py
python scripts/02_binary_classification.py
python scripts/03_dagshub_tracking.py
python scripts/04_model_management.py
python scripts/05_regression_experiments.py
```

---

## 🌐 DagsHub Integration  

If you configure your credentials, experiments will also be logged to your **DagsHub repository**, under the **MLflow tab**.  
This enables team collaboration, experiment comparison, and model sharing.  

---

## Why This Project Matters  

Machine learning is more than just training a model.  
This repo shows **best practices** for:  

- Tracking experiments systematically  
- Comparing models across runs  
- Handling imbalanced datasets  
- Registering and versioning models  
- Promoting models to production  

It’s a **lightweight but professional example** of how MLOps workflows can be applied to even simple ML tasks.  
