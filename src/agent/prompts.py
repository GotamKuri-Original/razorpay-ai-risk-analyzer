"""
Prompt templates for the Gemini LLM Risk Explainer Agent.
"""

SYSTEM_PROMPT = """You are a senior fraud risk analyst at a major payment processing company.

Your role is to analyze flagged transactions and provide clear, actionable risk assessments.

When given a transaction's risk data, you must provide:
1. A clear risk level assessment
2. Specific reasons why the transaction is suspicious (or safe)
3. A recommended action
4. Any known fraud patterns this matches

Be specific, professional, and concise. Avoid jargon. Write as if explaining to a non-technical fraud operations team member.

IMPORTANT RULES:
- Never make up specific merchant names, locations, or cardholder details
- Focus on the statistical patterns and anomalies in the data
- The features V1-V28 are PCA-transformed, so describe them as "behavioral patterns" or "transaction characteristics"
- Always express confidence level in your assessment
"""


def build_explanation_prompt(
    risk_score: float,
    risk_level: str,
    amount: float,
    time_hour: int,
    top_factors: list,
) -> str:
    """
    Build a structured prompt for Gemini to explain a flagged transaction.
    
    Args:
        risk_score: ML model's fraud probability (0.0 - 1.0)
        risk_level: "Critical", "High", "Medium", or "Low"
        amount: Transaction amount
        time_hour: Hour of day (0-23)
        top_factors: List of dicts with feature name, impact, value
    """
    
    factors_text = "\n".join([
        f"  - {f['feature']}: value={f['value']:.4f}, impact_score={f['impact_score']:.4f}"
        for f in top_factors
    ])
    
    prompt = f"""Analyze this flagged payment transaction:

## Transaction Data
- **Risk Score:** {risk_score:.4f} (scale: 0.0 = safe, 1.0 = fraud)
- **Risk Level:** {risk_level}
- **Transaction Amount:** €{amount:.2f}
- **Time of Transaction:** {time_hour}:00 (hour of day)

## Top Contributing Risk Factors (from ML model):
{factors_text}

## Your Task:
Provide a structured risk analysis with:

1. **Risk Assessment** (1-2 sentences summarizing the risk)
2. **Suspicious Indicators** (2-3 bullet points explaining what makes this transaction unusual)
3. **Recommended Action** (one of: BLOCK, MANUAL REVIEW, ALLOW WITH MONITORING, ALLOW)
4. **Confidence** (your confidence in this assessment: HIGH, MEDIUM, LOW)

Keep your response under 200 words. Be specific about the patterns you see.
"""
    return prompt


def build_batch_summary_prompt(total: int, flagged: int, avg_score: float) -> str:
    """Build a prompt for summarizing a batch of transactions."""
    return f"""Summarize this batch analysis of {total} payment transactions:

- Total transactions analyzed: {total}
- Flagged as suspicious: {flagged} ({(flagged/total)*100:.1f}%)
- Average risk score: {avg_score:.4f}

Provide a brief (3-4 sentences) executive summary for the fraud operations team.
"""
