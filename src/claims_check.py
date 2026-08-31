"""
Détection de claims publicitaires trompeuses

"""

import re

URGENCY_PATTERNS = [
    r"plus que \d+ (en stock|restant|disponible)",
    r"offre (se termine|expire) (dans|bientôt)",
    r"derni[eè]re chance",
    r"stock limit[ée]",
    r"only \d+ left",
    r"limited time",
    r"ends (today|tonight|soon)",
    r"hurry",
    r"d[ée]p[eê]chez[- ]vous",
]

UNPROVEN_SUPERLATIVES = [
    r"\ble meilleur\b(?!\s+(selon|d'après))",
    r"\bn[°o]\s?1\s+(mondial|du march[ée])\b",
    r"\bbest\b(?!\s+(rated by|according to))",
    r"#1 in the world",
    r"\b100\s?%\s+(garanti|guaranteed)\b",
    r"\brevolutionary\b",
    r"\brévolutionnaire\b",
]

FAKE_DISCOUNT_PATTERNS = [
    r"-\d{2,3}\s?%",
    r"jusqu'[àa] -\d{2,3}\s?%",
    r"up to \d{2,3}\s?% off",
]

TESTIMONIAL_FLAGS = [
    r"\d{1,3}(k|m)?\+?\s+(clients satisfaits|happy customers)",
    r"t[ée]moignage",
    r"verified purchase",
    r"as seen on",
]

CLAIM_CATEGORIES = {
    "fausse urgence": URGENCY_PATTERNS,
    "superlatif non prouvé": UNPROVEN_SUPERLATIVES,
    "réduction à vérifier": FAKE_DISCOUNT_PATTERNS,
    "témoignage à vérifier": TESTIMONIAL_FLAGS,
}


def _scan(text, patterns, label):
    hits = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            hits.append({"type": label, "matched_text": match.group(0)})
    return hits


def check_claims(text: str) -> dict:
    """
    Args:
        text: texte brut extrait de l'image par OCR (réutilise celui de
              disclosure_check.py, pas besoin de relancer l'OCR).

    Returns:
        {
            "claims_detected": [{"type": ..., "matched_text": ...}, ...],
            "claims_score": int  # 0 = rien détecté, 100 = beaucoup de red flags
        }
    """
    if not text or not text.strip():
        return {"claims_detected": [], "claims_score": 0}

    detected = []
    for label, patterns in CLAIM_CATEGORIES.items():
        detected += _scan(text, patterns, label)

    claims_score = min(len(detected) * 20, 100)

    return {
        "claims_detected": detected,
        "claims_score": claims_score,
    }


if __name__ == "__main__":
    sample = "Only 3 left! The #1 best product, -70% today, 10k happy customers"
    result = check_claims(sample)
    print(f"Score: {result['claims_score']}")
    for c in result["claims_detected"]:
        print(f"  - {c['type']}: \"{c['matched_text']}\"")