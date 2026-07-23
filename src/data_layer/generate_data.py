"""
generate_data.py
Synthetic Customer Churn Dataset Generator
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def generate_churn_data(n_samples=5000, random_state=42):
    """
    Synthetic customer churn data generate pannuthu.
    Binary classification: 0 = Stay, 1 = Churn
    """

    # Base classification data generate pannuvom
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_classes=2,
        weights=[0.75, 0.25],  # 75% stay, 25% churn - realistic imbalance
        random_state=random_state
    )

    # Feature names kudukurom, real churn dataset madhiri irukanumnu
    feature_names = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "num_support_calls",
        "contract_type_score",
        "internet_service_score",
        "payment_delay_days",
        "usage_frequency",
        "satisfaction_score",
        "age"
    ]

    df = pd.DataFrame(X, columns=feature_names)

    # Realistic ah scale pannuvom (synthetic values ah meaningful ranges ku kondu varuvom)
    df["tenure_months"] = np.abs(df["tenure_months"] * 10 + 24).round(0)
    df["monthly_charges"] = np.abs(df["monthly_charges"] * 20 + 65).round(2)
    df["total_charges"] = (df["tenure_months"] * df["monthly_charges"]).round(2)
    df["num_support_calls"] = np.abs(df["num_support_calls"] * 2 + 2).round(0)
    df["payment_delay_days"] = np.abs(df["payment_delay_days"] * 5).round(0)
    df["age"] = np.abs(df["age"] * 10 + 40).round(0)

    df["churn"] = y

    return df


if __name__ == "__main__":
    print("Synthetic churn data generate panra vela nadakuthu...")
    
    df = generate_churn_data(n_samples=5000)
    
    print(f"\nData shape: {df.shape}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nChurn distribution:\n{df['churn'].value_counts()}")
    print(f"\nMissing values:\n{df.isnull().sum().sum()}")

    # Raw data save pannuvom
    output_path = "data/raw/churn_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\nData saved to: {output_path}")
