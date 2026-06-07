# Deep Learning Tasks — Image & Text Classification

This repository contains **two deep learning mini-projects** built with PyTorch and Hugging Face Transformers, demonstrating **transfer learning**, **data augmentation / tokenization**, and **full training + evaluation pipelines**.

| # | Task | Dataset | Model | Technique |
|---|------|---------|-------|-----------|
| 1 | Image Classification | CIFAR-10 | ResNet18 (pretrained on ImageNet) | Transfer Learning + Data Augmentation |
| 2 | Text Classification (Sentiment Analysis) | IMDB (subset) | DistilBERT (pretrained) | Fine-tuning + Tokenization |

---

## 📁 Repository Structure

```
deep-learning-tasks/
├── README.md                       # ← you are here
├── requirements.txt                # All Python dependencies (pinned)
├── .gitignore
│
├── task1_image_classifier/
│   ├── src/train.py                # Training script
│   ├── src/inference.py            # Inference script
│   ├── notebooks/train_cifar.ipynb # Full training notebook
│   ├── models/                     # Saved model weights (.pth)
│   ├── results/                    # Training curves, confusion matrix
│   ├── docs/Task1_Report.md        # Detailed report (convert to PDF/DOCX)
│   └── README.md
│
└── task2_text_classifier/
    ├── src/train.py                # Fine-tuning script
    ├── src/inference.py            # Inference script
    ├── notebooks/train_imdb.ipynb  # Full training notebook
    ├── models/                     # Saved model + tokenizer
    ├── results/                    # Training curves, metrics
    ├── docs/Task2_Report.md        # Detailed report (convert to PDF/DOCX)
    └── README.md
```

---

## ⚙️ Environment Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/deep-learning-tasks.git
cd deep-learning-tasks
```

### 2. Create a virtual environment (Python 3.10+ recommended)
```bash
python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Optional) Verify GPU
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

---

## 🚀 Quick Start

### Task 1 — Image Classifier (CIFAR-10)
```bash
cd task1_image_classifier

# Train
python src/train.py --epochs 5 --batch_size 64

# Inference on a single image
python src/inference.py --image path/to/image.jpg --model models/resnet18_cifar10.pth
```

Or open the notebook:
```bash
jupyter notebook notebooks/train_cifar.ipynb
```

### Task 2 — Text Classifier (IMDB Sentiment)
```bash
cd task2_text_classifier

# Train (fine-tune DistilBERT)
python src/train.py --epochs 2 --batch_size 16

# Inference on a sentence
python src/inference.py --text "This movie was absolutely fantastic!" --model_dir models/distilbert_imdb
```

Or open the notebook:
```bash
jupyter notebook notebooks/train_imdb.ipynb
```

---

## 📊 Results Summary

| Task | Model | Test Accuracy | Notes |
|------|-------|---------------|-------|
| 1 — CIFAR-10 | ResNet18 (pretrained) | **~85–90%** after 5 epochs | Data augmentation: random crop + horizontal flip |
| 2 — IMDB | DistilBERT-base | **~90–92%** after 2 epochs | Fine-tuned on 5,000 train / 1,000 test subset |

Training curves and confusion matrices are saved in each task's `results/` folder.

---

## 💾 Large Files / Saved Models

Model weights are gitignored (too large for GitHub).  
After training, upload them to **Google Drive** and add the share link below:

- Task 1 model (`resnet18_cifar10.pth`, ~45 MB): _add Drive link here_
- Task 2 model (`distilbert_imdb/`, ~250 MB): _add Drive link here_

---

## 📌 Reproducibility

- Random seeds are fixed in both training scripts (`seed=42`)
- Exact package versions are pinned in `requirements.txt`
- Tested on: Python 3.10, PyTorch 2.2, CUDA 12.1 (also works on CPU)

---

## 👤 Author

Submitted for **InternSpark** Deep Learning task.
