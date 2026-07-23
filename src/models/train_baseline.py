"""
train_baseline.py
Baseline Models: Logistic Regression, Random Forest, XGBoost, LightGBM
"""

import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def load_processed_data():
    """Phase 2 la save pannina processed data ah load pannuthu"""
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
    y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test


def evaluate_model(model, model_name, X_test, y_test):
    """Model ah evaluate panni metrics print pannuthu"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"Model: {model_name}")
    print(f"{'='*50}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    return {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": auc
    }


def main():
    print("Baseline model training start aaguthu...\n")

    X_train, X_test, y_train, y_test = load_processed_data()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    results = []

    # 1. Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    results.append(evaluate_model(lr, "Logistic Regression", X_test, y_test))
    joblib.dump(lr, "models/saved/logistic_regression.pkl")

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    results.append(evaluate_model(rf, "Random Forest", X_test, y_test))
    joblib.dump(rf, "models/saved/random_forest.pkl")

    # 3. XGBoost
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        random_state=42, eval_metric="logloss"
    )
    xgb.fit(X_train, y_train)
    results.append(evaluate_model(xgb, "XGBoost", X_test, y_test))
    joblib.dump(xgb, "models/saved/xgboost.pkl")

    # 4. LightGBM
    lgbm = LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        random_state=42, verbose=-1
    )
    lgbm.fit(X_train, y_train)
    results.append(evaluate_model(lgbm, "LightGBM", X_test, y_test))
    joblib.dump(lgbm, "models/saved/lightgbm.pkl")

    # Summary table
    results_df = pd.DataFrame(results)
    print(f"\n{'='*50}")
    print("SUMMARY - All Models Comparison")
    print(f"{'='*50}")
    print(results_df.to_string(index=False))

    # Best model by F1-score
    best_model = results_df.loc[results_df["f1_score"].idxmax()]
    print(f"\nBest Model (by F1-Score): {best_model['model_name']}")

    results_df.to_csv("models/saved/baseline_results.csv", index=False)
    print("\nResults saved to models/saved/baseline_results.csv")
    print("All model files saved to models/saved/")


if __name__ == "__main__":
    main()
