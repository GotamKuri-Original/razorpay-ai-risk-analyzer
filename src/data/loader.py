"""
Data Loader Module.
Loads the credit card fraud dataset with validation and quality checks.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from src.config import DATASET_PATH, PCA_FEATURES, TARGET


def load_dataset(filepath: Path = DATASET_PATH) -> pd.DataFrame:
    """
    Load the credit card fraud dataset with validation.
    
    Args:
        filepath: Path to the CSV file.
        
    Returns:
        Validated pandas DataFrame.
        
    Raises:
        FileNotFoundError: If dataset file doesn't exist.
        ValueError: If dataset fails validation checks.
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Run 'python data/download_data.py' first."
        )

    print(f"📂 Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)

    # ─── Validation Checks ────────────────────────────────
    _validate_dataset(df)

    print(f"✅ Dataset loaded: {df.shape[0]:,} transactions, {df.shape[1]} features")
    
    # Quick stats
    fraud_count = df[TARGET].sum()
    legit_count = len(df) - fraud_count
    fraud_pct = (fraud_count / len(df)) * 100
    
    print(f"   Legitimate: {legit_count:,} ({100 - fraud_pct:.2f}%)")
    print(f"   Fraudulent: {fraud_count:,} ({fraud_pct:.3f}%)")
    print(f"   Imbalance ratio: 1:{int(legit_count / fraud_count)}")

    return df


def _validate_dataset(df: pd.DataFrame) -> None:
    """Run validation checks on the loaded dataset."""
    
    # Check required columns exist
    required_cols = PCA_FEATURES + ["Amount", "Time", TARGET]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    # Check for null values
    null_counts = df.isnull().sum()
    if null_counts.any():
        print(f"⚠️  Warning: Found null values:\n{null_counts[null_counts > 0]}")

    # Check target is binary
    unique_targets = df[TARGET].unique()
    if not set(unique_targets).issubset({0, 1}):
        raise ValueError(f"Target column must be binary (0/1), got: {unique_targets}")

    # Check data types
    numeric_cols = PCA_FEATURES + ["Amount", "Time"]
    for col in numeric_cols:
        if not np.issubdtype(df[col].dtype, np.number):
            raise ValueError(f"Column {col} is not numeric: {df[col].dtype}")


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """
    Get summary statistics for the dashboard.
    
    Returns:
        Dictionary with dataset statistics.
    """
    fraud_mask = df[TARGET] == 1
    
    return {
        "total_transactions": len(df),
        "total_fraud": int(fraud_mask.sum()),
        "total_legitimate": int((~fraud_mask).sum()),
        "fraud_percentage": round((fraud_mask.sum() / len(df)) * 100, 3),
        "avg_amount_legit": round(df.loc[~fraud_mask, "Amount"].mean(), 2),
        "avg_amount_fraud": round(df.loc[fraud_mask, "Amount"].mean(), 2),
        "max_amount": round(df["Amount"].max(), 2),
        "amount_std": round(df["Amount"].std(), 2),
    }
