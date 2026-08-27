"""
Gemini LLM Risk Explainer Agent.
Generates human-readable explanations for flagged transactions.
"""

import google.generativeai as genai
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.agent.prompts import SYSTEM_PROMPT, build_explanation_prompt


# Cache for explanations (avoid redundant API calls)
_explanation_cache: dict = {}


def _configure_gemini():
    """Configure the Gemini API client."""
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Set it in your .env file. "
            "Get a free key at: https://aistudio.google.com/apikey"
        )
    genai.configure(api_key=GEMINI_API_KEY)


def explain_risk(
    risk_score: float,
    risk_level: str,
    amount: float,
    time_val: float,
    top_factors: list,
) -> dict:
    """
    Generate an AI explanation for a flagged transaction.
    
    Args:
        risk_score: ML model's fraud probability (0-1)
        risk_level: Risk level string
        amount: Transaction amount
        time_val: Time value (seconds since first txn)
        top_factors: List of dicts with feature info
        
    Returns:
        Dict with explanation text, recommended action, and confidence.
    """
    # Skip LLM for obviously safe transactions
    if risk_score < 0.1:
        return {
            "explanation": "Transaction appears safe. No significant risk indicators detected.",
            "recommended_action": "ALLOW",
            "confidence": "HIGH",
            "source": "rule_based"
        }

    # Check cache
    cache_key = f"{risk_score:.4f}_{amount:.2f}"
    if cache_key in _explanation_cache:
        return _explanation_cache[cache_key]

    # Calculate hour from time value
    time_hour = int(time_val / 3600) % 24

    # Build the prompt
    prompt = build_explanation_prompt(
        risk_score=risk_score,
        risk_level=risk_level,
        amount=amount,
        time_hour=time_hour,
        top_factors=top_factors,
    )

    try:
        _configure_gemini()
        
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=SYSTEM_PROMPT,
        )

        response = model.generate_content(prompt)
        explanation_text = response.text

        # Parse recommended action from the response
        action = _extract_action(explanation_text)
        confidence = _extract_confidence(explanation_text)

        result = {
            "explanation": explanation_text,
            "recommended_action": action,
            "confidence": confidence,
            "source": "gemini_llm"
        }

        # Cache it
        _explanation_cache[cache_key] = result
        return result

    except Exception as e:
        # Fallback to template-based explanation
        print(f"⚠️ Gemini API error: {e}. Using fallback explanation.")
        return _fallback_explanation(risk_score, risk_level, amount, time_hour, top_factors)


def _extract_action(text: str) -> str:
    """Extract the recommended action from LLM response."""
    text_upper = text.upper()
    if "BLOCK" in text_upper:
        return "BLOCK"
    elif "MANUAL REVIEW" in text_upper:
        return "MANUAL REVIEW"
    elif "ALLOW WITH MONITORING" in text_upper or "MONITOR" in text_upper:
        return "ALLOW WITH MONITORING"
    return "ALLOW"


def _extract_confidence(text: str) -> str:
    """Extract confidence level from LLM response."""
    text_upper = text.upper()
    if "HIGH" in text_upper and "CONFIDENCE" in text_upper:
        return "HIGH"
    elif "LOW" in text_upper and "CONFIDENCE" in text_upper:
        return "LOW"
    return "MEDIUM"


def _fallback_explanation(
    risk_score: float,
    risk_level: str,
    amount: float,
    time_hour: int,
    top_factors: list,
) -> dict:
    """
    Template-based fallback when Gemini API is unavailable.
    Still provides useful information from the ML model.
    """
    # Build factor descriptions
    factor_lines = []
    for f in top_factors[:3]:
        factor_lines.append(f"- Feature '{f['feature']}' shows an unusual pattern (impact: {f['impact_score']:.3f})")

    factors_text = "\n".join(factor_lines)

    if risk_score >= 0.85:
        action = "BLOCK"
        assessment = f"CRITICAL RISK: This transaction has a very high fraud probability of {risk_score:.1%}."
    elif risk_score >= 0.65:
        action = "MANUAL REVIEW"
        assessment = f"HIGH RISK: This transaction has elevated fraud indicators with a score of {risk_score:.1%}."
    elif risk_score >= 0.35:
        action = "ALLOW WITH MONITORING"
        assessment = f"MEDIUM RISK: Some unusual patterns detected. Risk score: {risk_score:.1%}."
    else:
        action = "ALLOW"
        assessment = f"LOW RISK: Transaction appears mostly normal. Risk score: {risk_score:.1%}."

    time_note = ""
    if time_hour >= 0 and time_hour <= 5:
        time_note = f"\n- Transaction occurred at {time_hour}:00 (unusual late-night activity)"

    explanation = f"""**Risk Assessment:** {assessment}

**Suspicious Indicators:**
{factors_text}
- Transaction amount: €{amount:.2f}{time_note}

**Recommended Action:** {action}

*Note: This is an automated template analysis. LLM-powered detailed analysis is temporarily unavailable.*
"""

    return {
        "explanation": explanation,
        "recommended_action": action,
        "confidence": "MEDIUM",
        "source": "fallback_template"
    }
