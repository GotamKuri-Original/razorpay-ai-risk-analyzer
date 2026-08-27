"""
Explanation API routes — LLM-powered risk analysis.
"""

from fastapi import APIRouter, HTTPException
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.api.schemas import TransactionInput, ExplanationResponse
from src.model.predictor import predict_fraud
from src.agent.risk_explainer import explain_risk

router = APIRouter(prefix="/explain", tags=["Explanations"])


@router.post("", response_model=ExplanationResponse)
async def explain_transaction(transaction: TransactionInput):
    """Get an AI-powered risk explanation for a transaction."""
    try:
        tx_dict = transaction.model_dump()

        # First, get prediction
        prediction = predict_fraud(tx_dict)

        # Then, get LLM explanation
        explanation = explain_risk(
            risk_score=prediction["risk_score"],
            risk_level=prediction["risk_level"],
            amount=tx_dict["Amount"],
            time_val=tx_dict["Time"],
            top_factors=prediction["top_risk_factors"],
        )

        return ExplanationResponse(
            risk_score=prediction["risk_score"],
            risk_level=prediction["risk_level"],
            explanation=explanation["explanation"],
            recommended_action=explanation["recommended_action"],
            confidence=explanation["confidence"],
            source=explanation["source"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation error: {e}")
