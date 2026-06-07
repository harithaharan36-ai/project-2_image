"""
Run inference on a single sentence with the fine-tuned DistilBERT IMDB model.

Usage
-----
    python src/inference.py --text "I loved this film!" --model_dir models/distilbert_imdb
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def predict(text: str, model_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    enc = tokenizer(text, truncation=True, padding=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits
        probs  = torch.softmax(logits, dim=1)[0]
        pred   = int(probs.argmax().item())

    labels = ["negative", "positive"]
    return {
        "text": text,
        "label": labels[pred],
        "confidence": float(probs[pred].item()),
        "probs": {labels[i]: float(probs[i].item()) for i in range(len(labels))},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to classify")
    parser.add_argument("--model_dir", default="models/distilbert_imdb")
    args = parser.parse_args()

    result = predict(args.text, args.model_dir)
    print(f"\nText      : {result['text']}")
    print(f"Prediction: {result['label']}  ({result['confidence']*100:.2f}%)")
    print(f"Probs     : negative={result['probs']['negative']*100:.2f}% | "
          f"positive={result['probs']['positive']*100:.2f}%")


if __name__ == "__main__":
    main()
