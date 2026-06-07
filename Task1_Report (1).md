# Task 1 Report — CIFAR-10 Image Classifier (Transfer Learning)

> Convert this Markdown to PDF / DOCX with Pandoc, VS Code, or by pasting into Google Docs.
> Example: `pandoc Task1_Report.md -o Task1_Report.pdf`

---

## 1. Objective
Build a multi-class image classifier for the **CIFAR-10** dataset (10 classes, 32×32 colour images) using **transfer learning** from an ImageNet-pretrained convolutional backbone.

## 2. Dataset
- **CIFAR-10** — 60,000 colour images (50,000 train / 10,000 test) across 10 classes:  
  *airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.*
- Downloaded automatically through `torchvision.datasets.CIFAR10`.

## 3. Approach

### 3.1 Model — ResNet18 (pretrained on ImageNet)
- Loaded from `torchvision.models.resnet18(weights=IMAGENET1K_V1)`.
- The final fully-connected layer (1000 ImageNet logits) is replaced with `nn.Linear(512, 10)`.
- All layers remain trainable so the network can adapt low-level filters to CIFAR-10 statistics.

### 3.2 Data Augmentation (training only)
| Transform | Purpose |
|-----------|---------|
| `Resize(224)` | Match ResNet's expected input resolution |
| `RandomCrop(224, padding=8)` | Translational invariance |
| `RandomHorizontalFlip()` | Mirror invariance |
| `Normalize(IMAGENET mean/std)` | Match pretrained-weight statistics |

### 3.3 Training Setup
| Hyper-parameter | Value |
|-----------------|-------|
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Batch size | 64 |
| Epochs | 5 |
| Loss | CrossEntropyLoss |
| Device | CUDA GPU (CPU fallback) |
| Seed | 42 |

## 4. Results

### Training Curves
![Training curves](../results/training_curves.png)

### Confusion Matrix
![Confusion matrix](../results/confusion_matrix.png)

### Classification Report
See `results/classification_report.txt`. Typical numbers after 5 epochs:

| Metric | Value |
|--------|-------|
| Test Accuracy | **~85–90%** |
| Macro F1 | ~0.87 |
| Hardest classes | cat ↔ dog, bird ↔ deer |

## 5. Inference Instructions

```bash
python src/inference.py --image my_picture.jpg \
                       --model models/resnet18_cifar10.pth
```

Returns the top-3 class predictions with probabilities.

## 6. Reproducibility
- Random seeds fixed (NumPy + PyTorch).
- Exact package versions pinned in `requirements.txt`.
- Best model saved by validation accuracy.

## 7. Possible Improvements
- Train more epochs with cosine LR scheduler
- Use stronger augmentation (Cutout, MixUp, AutoAugment)
- Try ResNet50 / EfficientNet for higher accuracy
- Add label smoothing

## 8. Links
- 📂 Code repo: _add GitHub link here_
- 💾 Saved model (Google Drive): _add link here_
