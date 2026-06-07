"""
Task 2 — IMDB Sentiment Classifier by fine-tuning DistilBERT.

Features
--------
- Hugging Face Transformers + Datasets
- Pretrained `distilbert-base-uncased` (transfer learning)
- Tokenization with attention masks & padding
- Tracks train/val loss & accuracy each epoch -> training-curve plot
- Saves the fine-tuned model + tokenizer for inference
- Outputs classification report and confusion matrix

Usage
-----
    python src/train.py --epochs 2 --batch_size 16 --train_size 5000 --test_size 1000
"""

import argparse
import os
import random
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns


MODEL_NAME = "distilbert-base-uncased"
LABELS = ["negative", "positive"]


# --------------------------- utilities ---------------------------
def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_dataloaders(tokenizer, batch_size, train_size, test_size, max_len=256):
    ds = load_dataset("imdb")
    train_ds = ds["train"].shuffle(seed=42).select(range(train_size))
    test_ds  = ds["test"].shuffle(seed=42).select(range(test_size))

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_len)

    train_ds = train_ds.map(tok, batched=True)
    test_ds  = test_ds.map(tok,  batched=True)

    cols = ["input_ids", "attention_mask", "label"]
    train_ds.set_format("torch", columns=cols)
    test_ds.set_format("torch",  columns=cols)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size)
    return train_loader, test_loader


# --------------------------- train / eval ---------------------------
def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for batch in loader:
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        label = batch["label"].to(device)

        optimizer.zero_grad()
        out = model(input_ids=ids, attention_mask=mask, labels=label)
        out.loss.backward()
        optimizer.step()
        scheduler.step()

        loss_sum += out.loss.item() * label.size(0)
        correct  += (out.logits.argmax(1) == label).sum().item()
        total    += label.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    preds_all, labels_all = [], []
    for batch in loader:
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        label = batch["label"].to(device)

        out = model(input_ids=ids, attention_mask=mask, labels=label)
        loss_sum += out.loss.item() * label.size(0)
        preds = out.logits.argmax(1)
        correct += (preds == label).sum().item()
        total   += label.size(0)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(label.cpu().numpy())
    return loss_sum / total, correct / total, np.array(preds_all), np.array(labels_all)


# --------------------------- plots ---------------------------
def plot_curves(history, out_path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], "o-", label="Train")
    ax[0].plot(ep, history["val_loss"],   "o-", label="Val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(True)

    ax[1].plot(ep, history["train_acc"], "o-", label="Train")
    ax[1].plot(ep, history["val_acc"],   "o-", label="Val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(True)
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
    print(f"[plot] saved training curves -> {out_path}")


def plot_confusion(cm, out_path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS)
    plt.title("Confusion Matrix — IMDB Sentiment")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
    print(f"[plot] saved confusion matrix -> {out_path}")


# --------------------------- main ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--train_size", type=int, default=5000)
    parser.add_argument("--test_size",  type=int, default=1000)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    out_dir     = Path(args.out_dir)
    models_dir  = out_dir / "models" / "distilbert_imdb"
    results_dir = out_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device = {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    ).to(device)

    train_loader, test_loader = build_dataloaders(
        tokenizer, args.batch_size, args.train_size, args.test_size, args.max_len
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler   = get_linear_schedule_with_warmup(optimizer,
                                                  num_warmup_steps=int(0.1 * total_steps),
                                                  num_training_steps=total_steps)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        tl, ta = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        vl, va, _, _ = evaluate(model, test_loader, device)
        history["train_loss"].append(tl); history["train_acc"].append(ta)
        history["val_loss"].append(vl);   history["val_acc"].append(va)
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={tl:.4f} acc={ta:.4f} | val_loss={vl:.4f} acc={va:.4f}")

        if va > best_acc:
            best_acc = va
            model.save_pretrained(models_dir)
            tokenizer.save_pretrained(models_dir)
            print(f"  ↳ saved best model ({va:.4f}) -> {models_dir}")

    # Final eval from disk
    model = AutoModelForSequenceClassification.from_pretrained(models_dir).to(device)
    _, final_acc, preds, labels = evaluate(model, test_loader, device)
    print(f"\n[final] test accuracy = {final_acc:.4f}")

    report = classification_report(labels, preds, target_names=LABELS, digits=4)
    cm = confusion_matrix(labels, preds)
    print("\n=== Classification Report ===\n", report)

    plot_curves(history, results_dir / "training_curves.png")
    plot_confusion(cm, results_dir / "confusion_matrix.png")
    (results_dir / "classification_report.txt").write_text(report)
    (results_dir / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
