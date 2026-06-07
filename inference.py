"""
Run inference on a single image with the trained CIFAR-10 ResNet18 model.

Usage
-----
    python src/inference.py --image path/to/img.jpg --model models/resnet18_cifar10.pth
"""

import argparse
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


def load_model(model_path: str, device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    ckpt = torch.load(model_path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    return model.to(device).eval()


def preprocess(image_path: str) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(image_path).convert("RGB")
    return tfm(img).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default="models/resnet18_cifar10.pth")
    parser.add_argument("--topk",  type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, device)

    x = preprocess(args.image).to(device)
    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)[0]
        topk   = torch.topk(probs, k=args.topk)

    print(f"\nPredictions for: {args.image}\n" + "-" * 40)
    for prob, idx in zip(topk.values.cpu(), topk.indices.cpu()):
        print(f"  {CIFAR_CLASSES[idx]:<12s} {prob.item() * 100:6.2f}%")


if __name__ == "__main__":
    main()
