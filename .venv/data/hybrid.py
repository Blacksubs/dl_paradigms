from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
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
# 4. HYBRID LEARNING (Semi-Supervised VAE on MNIST)
# ==========================================
def run_hybrid():
    print("\n--- 4. Hybrid Learning (Semi-Supervised VAE on MNIST) ---")
    train_data = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    train_loader = DataLoader(train_data, batch_size=100, shuffle=True)

    class HybridVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU())
            self.fc_mu = nn.Linear(256, 20)
            self.fc_logvar = nn.Linear(256, 20)
            self.decoder = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())
            self.classifier = nn.Linear(256, 10)

        def forward(self, x):
            h = self.encoder(x)
            logits = self.classifier(h)
            mu, logvar = self.fc_mu(h), self.fc_logvar(h)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
            return logits, self.decoder(z).view(-1, 1, 28, 28), mu, logvar

    model = HybridVAE().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    total_losses = []
    gen_losses = []
    disc_losses = []
    for epoch in range(2):
        epoch_total_loss = 0.0
        epoch_gen_loss = 0.0
        epoch_disc_loss = 0.0
        total_examples = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits, x_recon, mu, logvar = model(x)

            # Generative loss (100% of batch) + Discriminative loss (10% labeled subset)
            gen_loss = F.binary_cross_entropy(x_recon, x) - 0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()) * 0.01
            disc_loss = F.cross_entropy(logits[:10], y[:10])
            total_loss = gen_loss + disc_loss

            total_loss.backward()
            optimizer.step()

            batch_size = x.size(0)
            epoch_total_loss += total_loss.item() * batch_size
            epoch_gen_loss += gen_loss.item() * batch_size
            epoch_disc_loss += disc_loss.item() * batch_size
            total_examples += batch_size

        print(
            f"Epoch {epoch + 1}/2 | "
            f"Total: {epoch_total_loss / total_examples:.4f} "
            f"(Gen: {epoch_gen_loss / total_examples:.4f}, "
            f"Disc: {epoch_disc_loss / total_examples:.4f})"
        )
        total_losses.append(epoch_total_loss / total_examples)
        gen_losses.append(epoch_gen_loss / total_examples)
        disc_losses.append(epoch_disc_loss / total_examples)

    chart_path = save_line_chart(
        "hybrid_training_losses.svg",
        "Hybrid MNIST Training Losses",
        "Epoch",
        "Loss",
        list(range(1, len(total_losses) + 1)),
        {
            "Total loss": total_losses,
            "Generative loss": gen_losses,
            "Discriminative loss": disc_losses,
        },
        WORKSPACE_ROOT / "plots",
    )
    print(f"Saved chart: {chart_path}")


if __name__ == "__main__":
    run_hybrid()