"""
Task 1 — CIFAR-10 Image Classifier using Transfer Learning (ResNet18).

Features
--------
- Pretrained ResNet18 (ImageNet) with replaced final FC layer
- Data augmentation: RandomCrop + RandomHorizontalFlip + Normalize
- Training & validation loops with accuracy/loss tracking
- Saves: model weights, training-curve plot, confusion matrix, metrics report

Usage
-----
    python src/train.py --epochs 5 --batch_size 64 --lr 1e-3
"""

import argparse
import os
import random
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# ----------------------------- utilities -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


def get_dataloaders(batch_size: int, data_dir: str):
    # ImageNet normalization stats (since we use a pretrained ImageNet model)
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tfms = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomCrop(224, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tfms = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10(root=data_dir, train=True,  download=True, transform=train_tfms)
    test_ds  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def build_model(num_classes: int = 10) -> nn.Module:
    """Pretrained ResNet18 with the final FC layer replaced for CIFAR-10."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Optionally freeze early layers for faster training:
    # for p in model.parameters(): p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ----------------------------- training -----------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total, correct, running_loss = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total   += x.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total, correct, running_loss = 0, 0, 0.0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        running_loss += loss.item() * x.size(0)
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        total   += x.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


# ----------------------------- plots -----------------------------
def plot_curves(history, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "o-", label="Train")
    axes[0].plot(epochs, history["val_loss"],   "o-", label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(epochs, history["train_acc"], "o-", label="Train")
    axes[1].plot(epochs, history["val_acc"],   "o-", label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(True)

    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
    print(f"[plot] saved training curves -> {out_path}")


def plot_confusion(cm, classes, out_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix — CIFAR-10")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
    print(f"[plot] saved confusion matrix -> {out_path}")


# ----------------------------- main -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir",  type=str, default=".")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    out_dir     = Path(args.out_dir)
    models_dir  = out_dir / "models";  models_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "results"; results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device = {device}")

    train_loader, test_loader = get_dataloaders(args.batch_size, args.data_dir)
    model = build_model().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    ckpt_path = models_dir / "resnet18_cifar10.pth"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc, _, _ = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss);   history["val_acc"].append(va_acc)

        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model_state_dict": model.state_dict(),
                        "classes": CIFAR_CLASSES,
                        "val_acc": va_acc}, ckpt_path)
            print(f"  ↳ saved best model ({va_acc:.4f}) -> {ckpt_path}")

    # Final evaluation with best model
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    _, final_acc, preds, labels = evaluate(model, test_loader, criterion, device)

    report = classification_report(labels, preds, target_names=CIFAR_CLASSES, digits=4)
    cm = confusion_matrix(labels, preds)
    print("\n=== Classification Report ===\n", report)

    # Save artifacts
    plot_curves(history, results_dir / "training_curves.png")
    plot_confusion(cm, CIFAR_CLASSES, results_dir / "confusion_matrix.png")
    (results_dir / "classification_report.txt").write_text(report)
    (results_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"\n[done] best val accuracy = {best_acc:.4f}")


if __name__ == "__main__":
    main()
