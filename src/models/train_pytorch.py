"""
train_pytorch.py
PyTorch Neural Network for Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)


# ---------------------------------------------------
# Step 1: Custom Dataset Class
# ---------------------------------------------------
class ChurnDataset(Dataset):
    """
    PyTorch DataLoader ku data ah feed pannurathukku
    custom Dataset class create pannuvom.
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------
# Step 2: Neural Network Architecture
# ---------------------------------------------------
class ChurnNet(nn.Module):
    """
    Simple Feedforward Neural Network:
    Input -> Hidden Layer 1 -> Hidden Layer 2 -> Output (sigmoid)
    """
    def __init__(self, input_dim):
        super(ChurnNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------
# Step 3: Load Data
# ---------------------------------------------------
def load_processed_data():
    X_train = pd.read_csv("data/processed/X_train.csv").values
    X_test = pd.read_csv("data/processed/X_test.csv").values
    y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
    y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------
# Step 4: Training Loop
# ---------------------------------------------------
def train_model(model, train_loader, epochs=50, lr=0.001):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()          # Gradients reset pannuthu
            outputs = model(X_batch)       # Forward pass
            loss = criterion(outputs, y_batch)  # Loss calculate pannuthu
            loss.backward()                # Backward pass (gradients calculate)
            optimizer.step()                # Weights update pannuthu
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / len(train_loader)
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

    return model


# ---------------------------------------------------
# Step 5: Evaluation
# ---------------------------------------------------
def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_proba = model(X_test_tensor).numpy().ravel()
        y_pred = (y_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print("Model: PyTorch Neural Network")
    print(f"{'='*50}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1, "roc_auc": auc}


# ---------------------------------------------------
# Main
# ---------------------------------------------------
def main():
    print("PyTorch training pipeline start aaguthu...\n")

    X_train, X_test, y_train, y_test = load_processed_data()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Dataset and DataLoader
    train_dataset = ChurnDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Model create pannuthu
    input_dim = X_train.shape[1]
    model = ChurnNet(input_dim)
    print(f"\nModel architecture:\n{model}")

    # Training
    print("\nTraining start aaguthu...")
    model = train_model(model, train_loader, epochs=50, lr=0.001)

    # Evaluation
    results = evaluate_model(model, X_test, y_test)

    # Compare with baseline
    baseline_results = pd.read_csv("models/saved/baseline_results.csv")
    print(f"\n{'='*50}")
    print("COMPARISON: PyTorch vs Baseline Models")
    print(f"{'='*50}")
    print(baseline_results.to_string(index=False))
    print(f"\nPyTorch NN F1-Score: {results['f1_score']:.4f}")

    # Save the model
    torch.save(model.state_dict(), "models/saved/pytorch_churn_model.pth")
    print("\nModel saved to models/saved/pytorch_churn_model.pth")


if __name__ == "__main__":
    main()
