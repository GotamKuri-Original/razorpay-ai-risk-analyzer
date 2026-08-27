"""
Dashboard data API routes.
"""

from fastapi import APIRouter, HTTPException
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.config import METRICS_PATH, DATASET_PATH
from src.api.schemas import DashboardStats, ModelMetrics

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/stats", response_model=DashboardStats)
async def get_dashboard_stats():
    """Get aggregated stats for the dashboard overview."""
    try:
        # Load metrics
        if not METRICS_PATH.exists():
            raise HTTPException(status_code=503, detail="Model metrics not found. Train the model first.")

        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)

        # Load basic dataset stats
        import pandas as pd
        if not DATASET_PATH.exists():
            raise HTTPException(status_code=503, detail="Dataset not found.")

        df = pd.read_csv(DATASET_PATH)
        fraud_count = int(df["Class"].sum())
        total = len(df)

        return DashboardStats(
            total_transactions=total,
            total_fraud=fraud_count,
            total_legitimate=total - fraud_count,
            fraud_percentage=round((fraud_count / total) * 100, 3),
            avg_amount_legit=round(df[df["Class"] == 0]["Amount"].mean(), 2),
            avg_amount_fraud=round(df[df["Class"] == 1]["Amount"].mean(), 2),
            model_auc_roc=metrics.get("auc_roc", 0),
            model_auc_pr=metrics.get("auc_pr", 0),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics", response_model=ModelMetrics)
async def get_model_metrics():
    """Get detailed model performance metrics."""
    try:
        if not METRICS_PATH.exists():
            raise HTTPException(status_code=503, detail="Metrics not found.")

        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)

        return ModelMetrics(**metrics)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sample-transactions")
async def get_sample_transactions():
    """Get a sample of transactions for the dashboard table."""
    try:
        import pandas as pd
        import numpy as np

        if not DATASET_PATH.exists():
            raise HTTPException(status_code=503, detail="Dataset not found.")

        df = pd.read_csv(DATASET_PATH)

        # Get 20 fraud + 30 legit samples for a meaningful demo
        fraud_samples = df[df["Class"] == 1].sample(n=min(20, len(df[df["Class"] == 1])), random_state=42)
        legit_samples = df[df["Class"] == 0].sample(n=30, random_state=42)
        samples = pd.concat([fraud_samples, legit_samples]).sample(frac=1, random_state=42)

        # Score each sample
        from src.model.predictor import predict_fraud

        results = []
        for _, row in samples.iterrows():
            tx_dict = row.to_dict()
            pred = predict_fraud(tx_dict)
            results.append({
                "amount": round(row["Amount"], 2),
                "time": round(row["Time"], 0),
                "actual_class": int(row["Class"]),
                "risk_score": round(pred["risk_score"], 4),
                "risk_level": pred["risk_level"],
                "is_fraud": pred["is_fraud"],
            })

        return {"transactions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
