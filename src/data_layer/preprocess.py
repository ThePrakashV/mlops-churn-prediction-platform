"""
preprocess.py
Data Preprocessing: Load -> Clean -> Scale -> Split -> Save
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path="data/raw/churn_data.csv"):
    """Raw CSV data ah load pannuthu"""
    df = pd.read_csv(path)
    return df


def check_missing_values(df):
    """Missing values irukka nu check pannuthu"""
    missing = df.isnull().sum().sum()
    print(f"Total missing values: {missing}")
    if missing > 0:
        df = df.dropna()
        print("Missing values rows drop pannitom.")
    return df


def split_features_target(df, target_col="churn"):
    """Features (X) and Target (y) ah separate pannuthu"""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def scale_features(X_train, X_test):
    """
    StandardScaler use panni features ah scale pannuthu.
    Scaler ah TRAIN data la mattum fit pannanum, adha TEST data ku
    apply pannanum (data leakage varaadhu nu confirm pannurathukku).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def main():
    print("Preprocessing pipeline start aaguthu...\n")

    # Step 1: Load
    df = load_data()
    print(f"Data loaded. Shape: {df.shape}")

    # Step 2: Missing values check
    df = check_missing_values(df)

    # Step 3: Features and Target split
    X, y = split_features_target(df)
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Step 4: Train/Test split (80/20, stratify pannuthu class imbalance handle pannurathukku)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")

    # Step 5: Scaling
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    print("\nFeature scaling done (StandardScaler).")

    # Step 6: Save processed data
    pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(
        "data/processed/X_train.csv", index=False
    )
    pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(
        "data/processed/X_test.csv", index=False
    )
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    # Step 7: Save the scaler object (production la same scaling apply pannurathukku romba mukkiyam)
    joblib.dump(scaler, "models/saved/scaler.pkl")

    print("\nAll processed files saved to data/processed/")
    print("Scaler saved to models/saved/scaler.pkl")
    print("\nPreprocessing complete!")


if __name__ == "__main__":
    main()
