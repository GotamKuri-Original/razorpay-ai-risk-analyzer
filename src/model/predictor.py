"""
Prediction module for loading the model and making inferences.
"""
import joblib
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import MODEL_PATH, RISK_LEVELS
from src.data.preprocessor import preprocess_single_transaction

# Global variable to cache the model in memory
_MODEL = None
_FEATURE_NAMES = None

def load_model():
    """Load the trained model into memory."""
    global _MODEL, _FEATURE_NAMES
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        _MODEL = joblib.load(MODEL_PATH)
        
        # XGBoost was trained on a numpy array, so it doesn't have feature_names_in_
        # We manually construct the feature names here based on the preprocessor
        from src.config import PCA_FEATURES
        _FEATURE_NAMES = PCA_FEATURES + ["Amount_scaled", "Time_hour", "Log_Amount"]
        
    return _MODEL, _FEATURE_NAMES

def get_risk_level(score: float) -> str:
    """Map a probability score to a risk level."""
    if score >= RISK_LEVELS["critical"]:
        return "Critical"
    elif score >= RISK_LEVELS["high"]:
        return "High"
    elif score >= RISK_LEVELS["medium"]:
        return "Medium"
    else:
        return "Low"

def get_top_risk_factors(transaction_features: np.ndarray, model, feature_names: list) -> List[Dict]:
    """
    Determine the most important features contributing to THIS specific prediction.
    A simple approach: multiply feature values by global feature importance.
    (For a more advanced approach, use SHAP values).
    """
    importances = model.feature_importances_
    names = feature_names
    
    # Simple proxy for local importance: value * global_importance
    # Note: This is a simplification. SHAP is better but heavier.
    feature_impacts = np.abs(transaction_features[0]) * importances
    
    # Sort descending
    top_indices = np.argsort(feature_impacts)[::-1][:5]
    
    factors = []
    for idx in top_indices:
        factors.append({
            "feature": str(names[idx]),
            "impact_score": float(feature_impacts[idx]),
            "value": float(transaction_features[0][idx])
        })
        
    return factors

def predict_fraud(transaction: dict) -> dict:
    """
    Score a single transaction.
    
    Args:
        transaction: Dict of raw transaction features.
        
    Returns:
        Dict containing score, risk level, and top factors.
    """
    model, feature_names = load_model()
    
    # Preprocess
    X = preprocess_single_transaction(transaction, feature_names)
    
    # Predict
    # predict_proba returns [[prob_legit, prob_fraud]]
    score = float(model.predict_proba(X)[0][1])
    
    risk_level = get_risk_level(score)
    top_factors = get_top_risk_factors(X, model, feature_names)
    
    return {
        "risk_score": score,
        "risk_level": risk_level,
        "is_fraud": score >= 0.5, # Default threshold, could be tuned
        "top_risk_factors": top_factors,
        "confidence": score if score >= 0.5 else (1.0 - score)
    }
