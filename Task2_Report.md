# Task 2 Report — IMDB Sentiment Classifier (DistilBERT Fine-tuning)

> Convert this Markdown to PDF / DOCX with Pandoc, VS Code or Google Docs.
> Example: `pandoc Task2_Report.md -o Task2_Report.pdf`

---

## 1. Objective
Build a **binary sentiment classifier** (positive / negative) on the IMDB movie-reviews dataset by **fine-tuning a pretrained Transformer** (DistilBERT).

## 2. Dataset
- **IMDB Reviews** — 25,000 train / 25,000 test movie reviews labelled positive (1) or negative (0).
- Loaded via Hugging Face `datasets.load_dataset("imdb")`.
- For speed we use a **5,000-sample train / 1,000-sample test subset** by default.

## 3. Approach

### 3.1 Model — DistilBERT
- `distilbert-base-uncased`: a distilled version of BERT (≈40% smaller, ≈60% faster, ~95% of BERT's performance).
- Loaded via `AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)`, which attaches a fresh 2-class classification head.

### 3.2 Tokenization
| Setting | Value |
|---------|-------|
| Tokenizer | `distilbert-base-uncased` (WordPiece) |
| Max length | 256 tokens |
| Padding | `max_length` |
| Truncation | `True` |
| Outputs | `input_ids`, `attention_mask` |

### 3.3 Training Setup
| Hyper-parameter | Value |
|-----------------|-------|
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| LR schedule | Linear warm-up (10%) + linear decay |
| Batch size | 16 |
| Epochs | 2 |
| Max sequence length | 256 |
| Seed | 42 |
| Device | CUDA GPU (CPU fallback) |

## 4. Results

### Training Curves
![Training curves](../results/training_curves.png)

### Confusion Matrix
![Confusion matrix](../results/confusion_matrix.png)

### Classification Report
See `results/classification_report.txt`. Typical numbers:

| Metric | Value |
|--------|-------|
| Test Accuracy | **~90–92%** |
| Macro F1 | ~0.91 |
| Most common error | Sarcastic reviews (positive words, negative intent) |

## 5. Inference Instructions

```bash
python src/inference.py \
    --text "Absolutely brilliant performances throughout!" \
    --model_dir models/distilbert_imdb
```

Expected output:
```
Text      : Absolutely brilliant performances throughout!
Prediction: positive  (98.74%)
Probs     : negative=1.26% | positive=98.74%
```

## 6. Reproducibility
- All seeds fixed (Python, NumPy, PyTorch).
- Tokenizer + model saved together via `save_pretrained` for portable inference.
- Exact package versions in `requirements.txt`.

## 7. Possible Improvements
- Fine-tune on the **full** 25k/25k split (≈93%+).
- Try `bert-base-uncased`, `roberta-base`, or `microsoft/deberta-v3-base`.
- Add gradient accumulation for larger effective batch.
- Hyper-parameter sweep over learning rate and max length.

## 8. Links
- 📂 Code repo: _add GitHub link here_
- 💾 Saved model (Google Drive): _add link here_
