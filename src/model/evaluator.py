"""
Model evaluation module.
Generates metrics and visualizations for the trained model.
"""
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import MODEL_PATH, SCALER_PATH, METRICS_PATH
from src.data.loader import load_dataset
from src.data.preprocessor import preprocess_data

def evaluate_model():
    """Evaluate the saved model and update metrics with curve data for the frontend."""
    if not MODEL_PATH.exists():
         print("❌ Model not found. Run trainer.py first.")
         return
         
    print("📊 Generating detailed evaluation metrics...")
    
    model = joblib.load(MODEL_PATH)
    
    # Load and preprocess data (we'll just use the test set)
    df = load_dataset()
    data_dict = preprocess_data(df)
    X_test = data_dict["X_test"]
    y_test = data_dict["y_test"]
    
    # Predict probabilities
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nConfusion Matrix:")
    print(f"True Negatives: {tn} | False Positives: {fp}")
    print(f"False Negatives: {fn} | True Positives: {tp}")
    
    # We want to save data for the frontend charts
    # We don't want to save *all* points (too big), so we downsample
    
    # ROC Curve Data
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
    # Sample ~50 points
    indices = np.linspace(0, len(fpr) - 1, 50, dtype=int)
    roc_data = {
         "fpr": fpr[indices].tolist(),
         "tpr": tpr[indices].tolist()
    }
    
    # Precision-Recall Curve Data
    precision, recall, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
    indices_pr = np.linspace(0, len(precision) - 1, 50, dtype=int)
    pr_data = {
         "precision": precision[indices_pr].tolist(),
         "recall": recall[indices_pr].tolist()
    }
    
    # Update metrics file
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
             metrics = json.load(f)
    else:
        metrics = {}
        
    metrics["confusion_matrix"] = {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }
    metrics["roc_curve"] = roc_data
    metrics["pr_curve"] = pr_data
    
    with open(METRICS_PATH, "w") as f:
         json.dump(metrics, f, indent=4)
         
    print(f"\n✅ Detailed metrics saved to {METRICS_PATH}")

if __name__ == "__main__":
    evaluate_model()
