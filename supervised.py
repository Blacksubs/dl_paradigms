from pathlib import Path

import random
from collections import deque
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from visualization import save_line_chart

# Automatic hardware acceleration detection (NVIDIA CUDA, Apple Silicon MPS, or CPU)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Running on device: {DEVICE}\n" + "=" * 45)


# ==========================================
# 1. SUPERVISED LEARNING (MLP on MNIST)
# ==========================================
def run_supervised():
    print("\n--- 1. Supervised Learning (MNIST) ---")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epoch_losses = []
    epoch_accuracies = []
    for epoch in range(2):
        epoch_loss = 0.0
        correct, total = 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
            epoch_loss += loss.item() * y.size(0)
        print(
            f"Epoch {epoch + 1}/2 | Loss: {epoch_loss / total:.4f} | "
            f"Accuracy: {correct / total:.2%}"
        )
        epoch_losses.append(epoch_loss / total)
        epoch_accuracies.append(correct / total * 100)

    epochs = list(range(1, len(epoch_losses) + 1))
    chart_dir = Path(__file__).resolve().parent / "plots"
    loss_chart = save_line_chart(
        "supervised_loss.svg",
        "Supervised MNIST Training Loss",
        "Epoch",
        "Cross-entropy loss",
        epochs,
        {"Training loss": epoch_losses},
        chart_dir,
    )
    accuracy_chart = save_line_chart(
        "supervised_accuracy.svg",
        "Supervised MNIST Training Accuracy",
        "Epoch",
        "Accuracy (%)",
        epochs,
        {"Training accuracy": epoch_accuracies},
        chart_dir,
    )
    print(f"Saved charts: {loss_chart} and {accuracy_chart}")

if __name__ == "__main__":
    run_supervised()