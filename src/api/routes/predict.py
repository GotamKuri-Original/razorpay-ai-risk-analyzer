"""
Prediction API routes.
"""

from fastapi import APIRouter, HTTPException
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.api.schemas import (
    TransactionInput,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)
from src.model.predictor import predict_fraud

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post("", response_model=PredictionResponse)
async def predict_single(transaction: TransactionInput):
    """Score a single transaction for fraud risk."""
    try:
        tx_dict = transaction.model_dump()
        result = predict_fraud(tx_dict)
        return PredictionResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Score multiple transactions for fraud risk."""
    try:
        predictions = []
        for tx in request.transactions:
            tx_dict = tx.model_dump()
            result = predict_fraud(tx_dict)
            predictions.append(PredictionResponse(**result))

        flagged = sum(1 for p in predictions if p.is_fraud)
        avg_score = sum(p.risk_score for p in predictions) / len(predictions) if predictions else 0

        return BatchPredictionResponse(
            predictions=predictions,
            total=len(predictions),
            flagged=flagged,
            avg_risk_score=avg_score,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {e}")
