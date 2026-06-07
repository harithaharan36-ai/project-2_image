# Task 1 — CIFAR-10 Image Classifier (Transfer Learning, ResNet18)

A 10-class image classifier built by **fine-tuning a pretrained ResNet18** (ImageNet weights) on the CIFAR-10 dataset.

## ✨ Highlights
- **Transfer learning** — ResNet18 pretrained on ImageNet
- **Data augmentation** — Random crop with padding + horizontal flip
- **ImageNet normalization** so pretrained features remain valid
- **Best-model checkpointing** by validation accuracy
- Saves training curves, confusion matrix, and classification report

## 🧰 Files
```
task1_image_classifier/
├── src/train.py             # Training script
├── src/inference.py         # Single-image inference
├── notebooks/train_cifar.ipynb
├── models/                  # Saved .pth checkpoint (after training)
├── results/                 # Plots + reports (after training)
└── docs/Task1_Report.md     # Detailed write-up (convert to PDF/DOCX)
```

## 🚀 Train

```bash
# From task1_image_classifier/
python src/train.py --epochs 5 --batch_size 64 --lr 1e-3
```

Useful flags:
| Flag | Default | Meaning |
|------|---------|---------|
| `--epochs` | 5 | Number of training epochs |
| `--batch_size` | 64 | Batch size |
| `--lr` | 1e-3 | Adam learning rate |
| `--data_dir` | `./data` | Where CIFAR-10 is downloaded |
| `--seed` | 42 | Random seed |

Outputs:
- `models/resnet18_cifar10.pth` — best model
- `results/training_curves.png`
- `results/confusion_matrix.png`
- `results/classification_report.txt`
- `results/history.json`

## 🔍 Inference

```bash
python src/inference.py --image sample.jpg --model models/resnet18_cifar10.pth
```

Example output:
```
Predictions for: sample.jpg
----------------------------------------
  cat           87.42%
  dog            6.13%
  deer           2.87%
```

## 📊 Expected Results
- **~85–90% test accuracy** after 5 epochs on a single GPU (~10 min)
- **~70–75%** on CPU within reasonable time (use `--epochs 2`)
