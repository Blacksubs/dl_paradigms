from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE_ROOT))
from visualization import save_line_chart


if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ==========================================
# 2. UNSUPERVISED LEARNING (Autoencoder on Fashion-MNIST)
# ==========================================
def run_unsupervised():
    print("\n--- 2. Unsupervised Learning (Fashion-MNIST) ---")
    train_data = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 16))
            self.decoder = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 784), nn.Sigmoid())

        def forward(self, x):
            return self.decoder(self.encoder(x)).view(-1, 1, 28, 28)

    model = Autoencoder().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epoch_losses = []
    for epoch in range(2):
        total_loss = 0.0
        total_examples = 0
        for x, _ in train_loader:  # Labels discarded
            x = x.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), x)
            loss.backward()
            optimizer.step()
            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size
        print(
            f"Epoch {epoch + 1}/2 | Reconstruction MSE: "
            f"{total_loss / total_examples:.4f}"
        )
        epoch_losses.append(total_loss / total_examples)

    chart_path = save_line_chart(
        "unsupervised_reconstruction_mse.svg",
        "Fashion-MNIST Autoencoder Reconstruction Loss",
        "Epoch",
        "Mean squared error",
        list(range(1, len(epoch_losses) + 1)),
        {"Reconstruction MSE": epoch_losses},
        WORKSPACE_ROOT / "plots",
    )
    print(f"Saved chart: {chart_path}")


if __name__ == "__main__":
    run_unsupervised()