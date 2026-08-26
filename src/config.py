"""
Configuration module for AI Payment Risk Analyzer.
Centralizes all paths, hyperparameters, and settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ─── Paths ───────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# File paths
DATASET_PATH = DATA_DIR / "creditcard.csv"
MODEL_PATH = MODELS_DIR / "fraud_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

# ─── Dataset ─────────────────────────────────────────────
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
# Backup: https://raw.githubusercontent.com/mlg-ulb/creditcardfraud/master/creditcard.csv

# ─── Model Hyperparameters ───────────────────────────────
MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "eval_metric": "aucpr",
    "use_label_encoder": False,
    "random_state": 42,
    "n_jobs": -1,
    # scale_pos_weight is calculated dynamically from data
}

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Features to use (V1-V28 from PCA + engineered features)
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = PCA_FEATURES + ["Amount", "Time"]
TARGET = "Class"

# ─── Risk Thresholds ────────────────────────────────────
# These may be tuned after model evaluation
DEFAULT_THRESHOLD = 0.5  # Will be optimized
RISK_LEVELS = {
    "critical": 0.85,
    "high": 0.65,
    "medium": 0.35,
    "low": 0.0,
}

# ─── Gemini API ──────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.0-flash"

# ─── API Settings ────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
API_TITLE = "AI Payment Risk Analyzer"
API_VERSION = "1.0.0"
