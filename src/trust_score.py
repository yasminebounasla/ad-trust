

AI_UNDISCLOSED_PENALTY = 50
AI_DISCLOSED_PENALTY = 10
CLAIMS_WEIGHT = 0.5  # claims_score (0-100) pèse jusqu'à 50 points de risque

THRESHOLDS = {
    "trustworthy": 80,
    "caution": 50,
}


def compute_trust_score(authenticity: dict, disclosure: dict, claims: dict) -> dict:
    """
    Args:
        authenticity: sortie de predict_authenticity() — {"is_ai_generated": bool, ...}
        disclosure: sortie de check_disclosure() — {"disclosure_found": bool, ...}
        claims: sortie de check_claims() — {"claims_score": int, ...}

    Returns:
        {"trust_score": int, "trust_level": str}
    """
    risk = 0

    if authenticity["is_ai_generated"] and not disclosure["disclosure_found"]:
        risk += AI_UNDISCLOSED_PENALTY
    elif authenticity["is_ai_generated"] and disclosure["disclosure_found"]:
        risk += AI_DISCLOSED_PENALTY

    risk += claims["claims_score"] * CLAIMS_WEIGHT
    risk = min(risk, 100)

    trust_score = round(100 - risk)

    if trust_score >= THRESHOLDS["trustworthy"]:
        level = "Trustworthy"
    elif trust_score >= THRESHOLDS["caution"]:
        level = "Caution advised"
    else:
        level = "High risk"

    return {"trust_score": trust_score, "trust_level": level}