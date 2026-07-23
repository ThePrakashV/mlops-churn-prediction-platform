"""
track_experiments.py
MLflow + W&B Experiment Tracking for All Models
"""

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import wandb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import mlflow.xgboost
import mlflow.lightgbm


# ---------------------------------------------------
# Data Loading
# ---------------------------------------------------
def load_processed_data():
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
    y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test


def compute_metrics(y_test, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }


# ---------------------------------------------------
# Track Sklearn/XGBoost/LightGBM Models
# ---------------------------------------------------
def track_sklearn_model(model, model_name, params, X_train, X_test, y_train, y_test, use_wandb):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        mlflow.log_metrics(metrics)

        # Model type ah check panni, correct MLflow flavor use pannuthu
        if model_name == "XGBoost":
            mlflow.xgboost.log_model(model, "model")
        elif model_name == "LightGBM":
            mlflow.lightgbm.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")

        print(f"\n[MLflow] {model_name} logged. F1: {metrics['f1_score']:.4f}")

        if use_wandb:
            wandb.init(project="mlops-churn-platform", name=model_name, config=params, reinit=True)
            wandb.log(metrics)
            wandb.finish()

    return metrics

# ---------------------------------------------------
# PyTorch Model (reused from Phase 4)
# ---------------------------------------------------
class ChurnDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class ChurnNet(nn.Module):
    def __init__(self, input_dim):
        super(ChurnNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def track_pytorch_model(X_train, X_test, y_train, y_test, use_wandb, epochs=50, lr=0.001, batch_size=32):
    params = {"epochs": epochs, "lr": lr, "batch_size": batch_size}

    if use_wandb:
        wandb.init(project="mlops-churn-platform", name="PyTorch_NN", config=params, reinit=True)

    with mlflow.start_run(run_name="PyTorch_NN"):
        mlflow.log_params(params)

        train_dataset = ChurnDataset(X_train.values, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        model = ChurnNet(X_train.shape[1])
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            if use_wandb:
                wandb.log({"train_loss": avg_loss, "epoch": epoch})

        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
            y_proba = model(X_test_tensor).numpy().ravel()
            y_pred = (y_proba >= 0.5).astype(int)

        metrics = compute_metrics(y_test, y_pred, y_proba)
        mlflow.log_metrics(metrics)

        input_example = X_test.values[:5].astype("float32")
        mlflow.pytorch.log_model(model, "model", input_example=input_example)

        print(f"\n[MLflow] PyTorch_NN logged. F1: {metrics['f1_score']:.4f}")

        if use_wandb:
            wandb.log(metrics)
            wandb.finish()

    return metrics

# ---------------------------------------------------
# Main
# ---------------------------------------------------
def main():
    USE_WANDB = False   # False pannunga na W&B skip pannalam

    mlflow.set_experiment("customer_churn_prediction")

    X_train, X_test, y_train, y_test = load_processed_data()

    all_results = []

    # 1. Logistic Regression
    params = {"max_iter": 1000, "random_state": 42}
    model = LogisticRegression(**params)
    m = track_sklearn_model(model, "Logistic_Regression", params, X_train, X_test, y_train, y_test, USE_WANDB)
    all_results.append({"model": "Logistic_Regression", **m})

    # 2. Random Forest
    params = {"n_estimators": 200, "random_state": 42, "n_jobs": -1}
    model = RandomForestClassifier(**params)
    m = track_sklearn_model(model, "Random_Forest", params, X_train, X_test, y_train, y_test, USE_WANDB)
    all_results.append({"model": "Random_Forest", **m})

    # 3. XGBoost
    params = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1, "random_state": 42, "eval_metric": "logloss"}
    model = XGBClassifier(**params)
    m = track_sklearn_model(model, "XGBoost", params, X_train, X_test, y_train, y_test, USE_WANDB)
    all_results.append({"model": "XGBoost", **m})

    # 4. LightGBM
    params = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1, "random_state": 42, "verbose": -1}
    model = LGBMClassifier(**params)
    m = track_sklearn_model(model, "LightGBM", params, X_train, X_test, y_train, y_test, USE_WANDB)
    all_results.append({"model": "LightGBM", **m})

    # 5. PyTorch NN
    m = track_pytorch_model(X_train, X_test, y_train, y_test, USE_WANDB)
    all_results.append({"model": "PyTorch_NN", **m})

    # Final Summary
    results_df = pd.DataFrame(all_results)
    print(f"\n{'='*60}")
    print("ALL EXPERIMENTS TRACKED - SUMMARY")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))

    best = results_df.loc[results_df["f1_score"].idxmax()]
    print(f"\nBest Overall Model: {best['model']} (F1: {best['f1_score']:.4f})")

    print("\nAll experiments logged to MLflow.")
    print("Run 'mlflow ui' in terminal to view the dashboard.")


if __name__ == "__main__":
    main()
