# Ad Trust

An AI-powered trust and compliance checker for advertising images. It combines
image authenticity detection, FTC disclosure verification, and manipulative
ad-copy analysis into a single trust score.

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Image classification | PyTorch, EfficientNet-B0 (transfer learning) | Detects whether an image is AI-generated |
| OCR | EasyOCR | Extracts on-image text for disclosure and claims analysis |
| Text analysis | Python `re` (regex) | Detects deceptive advertising claim patterns |
| Interface | Gradio | Interactive web demo |
| Training environment | Google Colab (T4 GPU) | Model training and fine-tuning |

![Ad Trust interface](image.png)

## Overview

Ad Trust answers three questions about an advertising image:

1. **Is it AI-generated?** — a fine-tuned CNN classifies the image as authentic
   or AI-generated.
2. **Is that disclosed?** — an OCR check looks for an AI-disclosure statement
   on the image itself, in line with FTC guidance on synthetic media in ads.
3. **Does the ad copy manipulate?** — the extracted text is scanned for
   deceptive advertising patterns: false urgency, unproven superlatives,
   unverified discounts, and fabricated testimonials.

These three signals are combined into a single **trust score (0–100)** with a
verdict — *Trustworthy*, *Caution advised*, or *High risk*.

## How it works

```
image ──► CNN (authenticity)  ──┐
        └─► OCR (disclosure)  ──┼──► trust_score.py ──► verdict
              └─► claims_check.py (ad-copy analysis) ─┘
```

- **Authenticity model**: EfficientNet-B0, fine-tuned via transfer learning
  on Google Colab (T4 GPU).
- **Disclosure check**: EasyOCR extracts on-image text and checks it against
  AI-disclosure keyword patterns.
- **Claims check**: rule-based text analysis (regex patterns) applied to the
  same OCR output, flagging common deceptive-advertising techniques.
- **Trust score**: weights image authenticity + disclosure compliance +
  claim red flags into a single interpretable score.

## Datasets

The authenticity model was trained and fine-tuned on three combined datasets,
to generalize across different image generators rather than overfitting to
one:

| Dataset | Source | Role |
|---|---|---|
| AI vs. Human-Generated Dataset | [Kaggle — alessandrasala79](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset) | Primary training set — 80k balanced images generated with Stable Diffusion v1.5 |
| CIFAKE (Stable Diffusion) | [Kaggle — kshitizregmi/cifake](https://www.kaggle.com/code/kshitizregmi/cifake) | Fine-tuning — additional Stable Diffusion coverage to reduce single-generator bias |
| DALL-E 3 Images | [Hugging Face — ehristoforu/dalle-3-images](https://huggingface.co/datasets/ehristoforu/dalle-3-images) | Fine-tuning — added coverage for DALL-E-style generations, which the base model initially misclassified |

The base model reached 99%+ accuracy on its original dataset but did not
generalize well to images from other generators (DALL-E, ChatGPT) — roughly
90% of those were misclassified as authentic. Fine-tuning on the combined
dataset above corrected this gap.

## Installation

```bash
git clone <repo-url>
cd ad-trust
pip install -r requirements.txt
```

## Usage

**Command line:**
```bash
python src/analyze.py path/to/image.jpg
```

**Interactive demo:**
```bash
python src/demo/app.py
```

## Project structure

```
ad-trust/
├── src/
│   ├── analyze.py               # Orchestrates all checks into one result
│   ├── claims_check.py          # Deceptive ad-copy claim detection
│   ├── disclosure_check.py      # OCR-based FTC disclosure detection
│   ├── trust_score.py           # Combines signals into a final trust score
│   ├── merge_datasets.py        # Combines the three datasets for training
│   ├── train_ai_image_detector.py  # Initial EfficientNet-B0 training
│   ├── finetune_combined.py     # Fine-tuning on the merged dataset
│   └── demo/
│       └── app.py               # Gradio interface
├── model_v2.pth                  # Fine-tuned EfficientNet-B0 weights
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations

- The authenticity model is trained on general AI-vs-real image data, not
  advertising-specific creatives — accuracy may vary on stylized ad formats.
- Generalization is limited to the generators represented in training data
  (Stable Diffusion, DALL-E). Newer or unseen generators may not be reliably
  detected.
- The claims check is rule-based (pattern matching), not a trained
  classifier — it catches common phrasing but can miss more subtle or
  rephrased manipulative claims.

## License

MIT