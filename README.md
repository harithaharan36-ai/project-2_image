# project-2_image
deep-learning-tasks/
├── README.md                  ← main repo README (setup + quick start)
├── requirements.txt           ← pinned versions for reproducibility
├── .gitignore                 ← excludes venv, data, *.pth, model dirs
│
├── task1_image_classifier/    ← CIFAR-10 + ResNet18 (transfer learning)
│   ├── README.md
│   ├── src/train.py           ← full training script (CLI flags)
│   ├── src/inference.py       ← single-image inference
│   ├── notebooks/train_cifar.ipynb
│   └── docs/Task1_Report.md   ← convert to PDF/DOCX for submission
│
└── task2_text_classifier/     ← IMDB + DistilBERT (fine-tuning)
    ├── README.md
    ├── src/train.py           ← full fine-tuning script (CLI flags)
    ├── src/inference.py       ← single-sentence inference
    ├── notebooks/train_imdb.ipynb
    └── docs/Task2_Report.md   ← convert to PDF/DOCX for submission
