# Task 2 — IMDB Sentiment Classifier (DistilBERT Fine-tuning)

A binary sentiment classifier built by **fine-tuning DistilBERT** (`distilbert-base-uncased`) on the IMDB movie-reviews dataset.

## ✨ Highlights
- **Transfer learning** with a pretrained Transformer
- **Tokenization** with attention masks and padding (`max_length=256`)
- Linear warm-up learning-rate scheduler
- Saves the full model + tokenizer for portable inference
- Outputs training curves, confusion matrix, classification report

## 🧰 Files
```
task2_text_classifier/
├── src/train.py             # Fine-tuning script
├── src/inference.py         # Single-sentence inference
├── notebooks/train_imdb.ipynb
├── models/distilbert_imdb/  # Saved model + tokenizer (after training)
├── results/                 # Plots + reports (after training)
└── docs/Task2_Report.md     # Detailed write-up
```

## 🚀 Train

```bash
# From task2_text_classifier/
python src/train.py --epochs 2 --batch_size 16 --train_size 5000 --test_size 1000
```

Useful flags:
| Flag | Default | Meaning |
|------|---------|---------|
| `--epochs` | 2 | Fine-tuning epochs |
| `--batch_size` | 16 | Batch size |
| `--lr` | 2e-5 | AdamW learning rate |
| `--train_size` | 5000 | IMDB train subset size (keeps it fast) |
| `--test_size` | 1000 | IMDB test subset size |
| `--max_len` | 256 | Max token length |

> 💡 To train on the full 25,000 / 25,000 IMDB split, pass `--train_size 25000 --test_size 25000`. Requires GPU.

Outputs:
- `models/distilbert_imdb/` — best model + tokenizer
- `results/training_curves.png`
- `results/confusion_matrix.png`
- `results/classification_report.txt`
- `results/history.json`

## 🔍 Inference

```bash
python src/inference.py --text "Absolutely brilliant performances!" \
                        --model_dir models/distilbert_imdb
```

Example output:
```
Text      : Absolutely brilliant performances!
Prediction: positive  (98.74%)
Probs     : negative=1.26% | positive=98.74%
```

## 📊 Expected Results
- **~90–92% test accuracy** on a 1,000-sample test subset after 2 epochs (~5 min on GPU).
- Full IMDB fine-tune typically reaches **~93%** with DistilBERT.
