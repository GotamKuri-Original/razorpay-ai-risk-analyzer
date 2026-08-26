"""
Model training pipeline for AI Payment Risk Analyzer.
"""
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import MODEL_PARAMS, MODEL_PATH, METRICS_PATH, TARGET
from src.data.loader import load_dataset
from src.data.preprocessor import preprocess_data

import json


def train_model():
    """Train and evaluate the XGBoost fraud detection model."""
    print("🚀 Starting Model Training Pipeline...\n")
    
    # 1. Load Data
    try:
        df = load_dataset()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return False
        
    # 2. Preprocess
    data_dict = preprocess_data(df)
    X_train = data_dict["X_train"]
    y_train = data_dict["y_train"]
    X_test = data_dict["X_test"]
    y_test = data_dict["y_test"]
    feature_names = data_dict["feature_names"]
    
    # Calculate scale_pos_weight for imbalanced data
    # Ratio of negative class to positive class
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    print(f"\n⚖️ Class Imbalance Handling:")
    print(f"   Negatives (Legit): {neg_count:,}")
    print(f"   Positives (Fraud): {pos_count:,}")
    print(f"   Setting scale_pos_weight to {scale_pos_weight:.2f}")
    
    # Update model parameters
    params = MODEL_PARAMS.copy()
    params["scale_pos_weight"] = scale_pos_weight
    
    # 3. Train Model
    print("\n🧠 Training XGBoost Classifier...")
    model = xgb.XGBClassifier(**params)
    
    # Fit the model
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
    
    # 4. Evaluate
    print("\n📊 Evaluating Model...")
    
    # Predict probabilities (for ROC, PR curves)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Predict classes (with default 0.5 threshold)
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    auc_pr = average_precision_score(y_test, y_pred_proba)
    
    print(f"\n📈 Results:")
    print(f"   AUC-ROC: {auc_roc:.4f}")
    print(f"   AUC-PR:  {auc_pr:.4f}")
    
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    
    # 5. Extract Feature Importance
    importance_dict = dict(zip(feature_names, model.feature_importances_))
    # Sort by importance (descending)
    sorted_importance = {k: float(v) for k, v in sorted(importance_dict.items(), key=lambda item: item[1], reverse=True)}
    
    print("\n🌟 Top 5 Important Features:")
    for i, (feat, imp) in enumerate(list(sorted_importance.items())[:5]):
         print(f"   {i+1}. {feat}: {imp:.4f}")
         
    # 6. Save Model & Metrics
    print("\n💾 Saving artifacts...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"   Model saved to {MODEL_PATH}")
    
    metrics = {
        "auc_roc": float(auc_roc),
        "auc_pr": float(auc_pr),
        "feature_importance": sorted_importance
    }
    with open(METRICS_PATH, "w") as f:
         json.dump(metrics, f, indent=4)
    print(f"   Metrics saved to {METRICS_PATH}")
    
    print("\n✅ Training Pipeline Complete!")
    return True

if __name__ == "__main__":
    train_model()
