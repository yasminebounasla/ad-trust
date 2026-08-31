"""
Analyse complète d'une image publicitaire : authenticité + conformité + claims

"""

import sys
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from disclosure_check import check_disclosure
from claims_check import check_claims
from trust_score import compute_trust_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

val_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def build_model():
    model = models.efficientnet_b0(weights=None)
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, 2)
    return model.to(DEVICE)


def load_model(path="model_v2.pth"):
    model = build_model()
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


def predict_authenticity(image_path, model):
    img = Image.open(image_path).convert("RGB")
    img_tensor = val_transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(img_tensor)
        prob_ia = torch.softmax(output, dim=1)[0][1].item()
    return {
        "is_ai_generated": prob_ia > 0.5,
        "confidence": prob_ia if prob_ia > 0.5 else 1 - prob_ia,
    }


def analyze(image_path, model):
    """Combine les 4 vérifications en un seul verdict de confiance."""
    authenticity = predict_authenticity(image_path, model)
    disclosure = check_disclosure(image_path)

    # IMPORTANT : disclosure_check.py doit renvoyer le texte brut extrait par
    # l'OCR (ex: disclosure["raw_text"]) pour qu'on puisse le réutiliser ici
    # sans relancer l'OCR une deuxième fois. Si ce champ n'existe pas encore,
    # ajoute-le dans check_disclosure() -> return {..., "raw_text": extracted_text}
    ocr_text = disclosure.get("raw_text", "")
    claims = check_claims(ocr_text)

    trust = compute_trust_score(authenticity, disclosure, claims)

    return {
        "is_ai_generated": authenticity["is_ai_generated"],
        "confidence": round(authenticity["confidence"], 3),
        "disclosure_found": disclosure["disclosure_found"],
        "matched_keywords": disclosure["matched_keywords"],
        "claims_detected": claims["claims_detected"],
        "claims_score": claims["claims_score"],
        "trust_score": trust["trust_score"],
        "trust_level": trust["trust_level"],
    }


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else "ai.png"
    model = load_model()
    result = analyze(image_path, model)

    print(f"\n--- Analyse de {image_path} ---")
    print(f"Généré par IA        : {result['is_ai_generated']} ({result['confidence']:.1%})")
    print(f"Divulgation trouvée  : {result['disclosure_found']} {result['matched_keywords']}")
    print(f"Claims détectées     : {len(result['claims_detected'])} (score {result['claims_score']})")
    for c in result["claims_detected"]:
        print(f"   - {c['type']}: \"{c['matched_text']}\"")
    print(f"Trust score          : {result['trust_score']}/100 — {result['trust_level']}")