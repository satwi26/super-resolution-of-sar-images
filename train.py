import torch
from torch.utils.data import DataLoader

from dataset import SARPretrainDataset
from model_soan import SOAN_SR
from losses import TVLoss


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Dataset & Loader
dataset = SARPretrainDataset(
    lr_path="data/patches/pretrain/lr_all.npy",
    hr_path="data/patches/pretrain/hr_all.npy"
)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

# Model
model = SOAN_SR(num_blocks=8).to(device)

# Losses
mse_loss = torch.nn.MSELoss()
tv_loss = TVLoss(weight=1e-6)

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training
epochs = 100  # paper uses 100; we start small

for epoch in range(epochs):
    total_loss = 0.0

    for lr, hr in loader:
        lr = lr.to(device)
        hr = hr.to(device)

        sr = model(lr)

        loss = mse_loss(sr, hr) + tv_loss(sr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss/len(loader):.6f}")
torch.save(model.state_dict(), "model.pth")

print("Training completed.")
