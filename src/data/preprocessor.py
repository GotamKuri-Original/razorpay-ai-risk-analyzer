"""
Data Preprocessor Module.
Handles feature engineering, scaling, and train/test splitting.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from src.config import (
    PCA_FEATURES,
    TARGET,
    TEST_SIZE,
    RANDOM_STATE,
    SCALER_PATH,
)


def preprocess_data(df: pd.DataFrame) -> dict:
    """
    Full preprocessing pipeline:
    1. Feature engineering (Hour, LogAmount)
    2. Scale Amount and Time
    3. Stratified train/test split
    4. Save scaler for inference
    
    Args:
        df: Raw dataset DataFrame.
        
    Returns:
        Dictionary with X_train, X_test, y_train, y_test, feature_names, scaler.
    """
    print("🔧 Preprocessing data...")

    df = df.copy()

    # ─── Feature Engineering ──────────────────────────────
    df = _engineer_features(df)

    # ─── Define final feature set ─────────────────────────
    engineered_features = ["Amount_scaled", "Time_hour", "Log_Amount"]
    feature_names = PCA_FEATURES + engineered_features
    
    X = df[feature_names].values
    y = df[TARGET].values

    # ─── Stratified Train/Test Split ──────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y  # Preserve fraud ratio in both sets
    )

    print(f"   Train set: {X_train.shape[0]:,} samples ({y_train.sum():,} fraud)")
    print(f"   Test set:  {X_test.shape[0]:,} samples ({y_test.sum():,} fraud)")
    print(f"   Features:  {len(feature_names)}")
    print(f"✅ Preprocessing complete")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
    }


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features from raw data.
    
    Features added:
    - Amount_scaled: StandardScaler on Amount (V1-V28 already PCA-scaled)
    - Time_hour: Hour of day extracted from Time (seconds since first txn)
    - Log_Amount: Log-transformed Amount to handle skewness
    """
    # Scale Amount (V1-V28 are already scaled from PCA)
    scaler = StandardScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

    # Save scaler for inference later
    joblib.dump(scaler, SCALER_PATH)
    print(f"   💾 Scaler saved to {SCALER_PATH}")

    # Extract hour from Time (Time = seconds elapsed since first transaction)
    # Transactions span ~48 hours, so we can extract hour-of-day
    df["Time_hour"] = (df["Time"] / 3600).astype(int) % 24

    # Log-transform Amount (handles right-skewed distribution)
    df["Log_Amount"] = np.log1p(df["Amount"])

    return df


def preprocess_single_transaction(transaction: dict, feature_names: list) -> np.ndarray:
    """
    Preprocess a single transaction for prediction.
    Used by the API for real-time scoring.
    
    Args:
        transaction: Dict with transaction features (V1-V28, Amount, Time).
        feature_names: List of feature names the model expects.
        
    Returns:
        Numpy array ready for model prediction.
    """
    # Load the saved scaler
    scaler = joblib.load(SCALER_PATH)

    # Engineer features
    amount = transaction.get("Amount", 0)
    time_val = transaction.get("Time", 0)

    features = {}
    
    # PCA features (V1-V28) — pass through as-is
    for f in PCA_FEATURES:
        features[f] = transaction.get(f, 0.0)

    # Engineered features
    features["Amount_scaled"] = scaler.transform([[amount]])[0][0]
    features["Time_hour"] = int(time_val / 3600) % 24
    features["Log_Amount"] = np.log1p(amount)

    # Build feature vector in correct order
    feature_vector = [features[f] for f in feature_names]
    return np.array([feature_vector])
