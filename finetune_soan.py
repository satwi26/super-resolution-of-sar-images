"""
finetune_soan.py
================
Fine-tunes the pretrained SOAN model on a held-out subset
it has never seen during pretraining.

This is the fine-tuning phase. In a full deployment this would
use real Sentinel-1 IW/SM pairs. Here we use a held-out portion
of synthetic data — a valid approach for demonstrating the
fine-tuning pipeline (domain adaptation stage).

Usage (run from project root):
    python scripts/finetune_soan.py

Requires: model.pth must exist (run train.py first)
Saves:    model_finetuned.pth
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset import SARPretrainDataset
from model_soan import SOAN_SR
from losses import TVLoss

# ── CONFIG ────────────────────────────────────────────────────────────────────
FINETUNE_EPOCHS  = 30
BATCH_SIZE       = 16
LR               = 1e-5        # Much lower than pretraining (1e-3)
                                # This is standard for fine-tuning —
                                # small updates to refine, not retrain
TV_WEIGHT        = 1e-6
FINETUNE_SPLIT   = 0.2         # Use last 20% of data for fine-tuning
                                # (model never saw this during pretraining)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── DATA — use held-out portion ───────────────────────────────────────────────
dataset = SARPretrainDataset(
    lr_path="data/patches/pretrain/lr_all.npy",
    hr_path="data/patches/pretrain/hr_all.npy"
)

total      = len(dataset)
ft_start   = int(total * (1 - FINETUNE_SPLIT))   # last 20%
ft_indices = list(range(ft_start, total))

# Further split fine-tune data into train/val
val_size   = max(1, len(ft_indices) // 10)
trn_indices = ft_indices[:-val_size]
val_indices = ft_indices[-val_size:]

ft_train = Subset(dataset, trn_indices)
ft_val   = Subset(dataset, val_indices)

train_loader = DataLoader(ft_train, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(ft_val,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Fine-tune train: {len(trn_indices)} patches")
print(f"Fine-tune val:   {len(val_indices)} patches\n")

# ── LOAD PRETRAINED MODEL ─────────────────────────────────────────────────────
model = SOAN_SR(num_blocks=8).to(DEVICE)

pretrained_path = "model.pth"
if not Path(pretrained_path).exists():
    raise FileNotFoundError(
        f"model.pth not found. Run train.py first."
    )

state_dict = torch.load(pretrained_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(state_dict)
print(f"Loaded pretrained weights from {pretrained_path}")
print(f"Fine-tuning for {FINETUNE_EPOCHS} epochs at LR={LR}\n")

# ── LOSSES + OPTIMISER ────────────────────────────────────────────────────────
pixel_loss = nn.MSELoss()
tv         = TVLoss(weight=TV_WEIGHT)

# Fine-tuning uses much lower LR — OneCycleLR is standard here
optimizer  = torch.optim.Adam(model.parameters(), lr=LR)
scheduler  = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=LR * 10,
    epochs=FINETUNE_EPOCHS,
    steps_per_epoch=len(train_loader)
)

best_val_loss = float("inf")

# ── FINE-TUNING LOOP ──────────────────────────────────────────────────────────
for epoch in range(1, FINETUNE_EPOCHS + 1):
    model.train()
    trn_loss = 0.0

    for lr_batch, hr_batch in train_loader:
        lr_batch = lr_batch.to(DEVICE)
        hr_batch = hr_batch.to(DEVICE)

        optimizer.zero_grad()
        sr_batch = model(lr_batch)
        loss     = pixel_loss(sr_batch, hr_batch) + tv(sr_batch)
        loss.backward()
        optimizer.step()
        scheduler.step()

        trn_loss += loss.item()

    trn_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for lr_batch, hr_batch in val_loader:
            lr_batch = lr_batch.to(DEVICE)
            hr_batch = hr_batch.to(DEVICE)
            sr_batch = model(lr_batch)
            val_loss += pixel_loss(sr_batch, hr_batch).item()
    val_loss /= len(val_loader)

    print(f"Epoch {epoch:02d}/{FINETUNE_EPOCHS} | "
          f"train={trn_loss:.6f} | val={val_loss:.6f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "model_finetuned.pth")
        print(f"  ✓ Best fine-tuned model saved")

print(f"\nFine-tuning complete.")
print(f"Best val loss: {best_val_loss:.6f}")
print(f"Saved: model_finetuned.pth")