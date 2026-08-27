"""
Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class TransactionInput(BaseModel):
    """Input schema for a single transaction."""
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = Field(default=0.0, ge=0, description="Transaction amount in euros")
    Time: float = Field(default=0.0, ge=0, description="Seconds since first transaction")


class RiskFactor(BaseModel):
    """A single risk factor contributing to the prediction."""
    feature: str
    impact_score: float
    value: float


class PredictionResponse(BaseModel):
    """Response schema for a prediction."""
    risk_score: float = Field(description="Fraud probability 0.0-1.0")
    risk_level: str = Field(description="Critical/High/Medium/Low")
    is_fraud: bool = Field(description="Whether the model flags this as fraud")
    top_risk_factors: List[RiskFactor]
    confidence: float


class ExplanationRequest(BaseModel):
    """Request schema for an LLM explanation."""
    transaction: TransactionInput
    risk_score: Optional[float] = None  # If not provided, we'll predict first


class ExplanationResponse(BaseModel):
    """Response schema for an LLM explanation."""
    risk_score: float
    risk_level: str
    explanation: str
    recommended_action: str
    confidence: str
    source: str = Field(description="gemini_llm or fallback_template")


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    transactions: List[TransactionInput]


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[PredictionResponse]
    total: int
    flagged: int
    avg_risk_score: float


class ModelMetrics(BaseModel):
    """Model performance metrics."""
    auc_roc: float
    auc_pr: float
    confusion_matrix: Optional[dict] = None
    feature_importance: Optional[dict] = None


class DashboardStats(BaseModel):
    """Aggregated statistics for the dashboard."""
    total_transactions: int
    total_fraud: int
    total_legitimate: int
    fraud_percentage: float
    avg_amount_legit: float
    avg_amount_fraud: float
    model_auc_roc: float
    model_auc_pr: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    gemini_configured: bool
