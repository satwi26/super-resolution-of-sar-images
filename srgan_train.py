"""
train_srgan.py
==============
Trains SRGAN on the same dataset as SOAN for fair comparison.

Usage (run from project root):
    python scripts/train_srgan.py

Saves: model_srgan.pth
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset import SARPretrainDataset
from srgan import SRGANGenerator, SRGANDiscriminator
from losses import TVLoss

# ── CONFIG ────────────────────────────────────────────────────────────────────
EPOCHS     = 100
BATCH_SIZE = 16
LR_G       = 1e-4      # Generator learning rate
LR_D       = 1e-4      # Discriminator learning rate
ADV_WEIGHT = 1e-3      # Weight of adversarial loss vs pixel loss
TV_WEIGHT  = 1e-6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── DATA ──────────────────────────────────────────────────────────────────────
dataset = SARPretrainDataset(
    lr_path="data/patches/pretrain/lr_all.npy",
    hr_path="data/patches/pretrain/hr_all.npy"
)

val_size = max(1, int(len(dataset) * 0.1))
trn_size = len(dataset) - val_size
train_ds, val_ds = random_split(
    dataset, [trn_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train: {trn_size}  Val: {val_size}\n")

# ── MODELS ────────────────────────────────────────────────────────────────────
G = SRGANGenerator().to(DEVICE)
D = SRGANDiscriminator().to(DEVICE)

# ── LOSSES ────────────────────────────────────────────────────────────────────
pixel_loss = nn.MSELoss()
adv_loss   = nn.BCELoss()
tv_loss    = TVLoss(weight=TV_WEIGHT)

# ── OPTIMISERS ────────────────────────────────────────────────────────────────
opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(0.9, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=LR_D, betas=(0.9, 0.999))

best_val_loss = float("inf")

# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
for epoch in range(1, EPOCHS + 1):
    G.train()
    D.train()

    epoch_g_loss = 0.0
    epoch_d_loss = 0.0

    for lr_batch, hr_batch in train_loader:
        lr_batch = lr_batch.to(DEVICE)
        hr_batch = hr_batch.to(DEVICE)
        batch_n  = lr_batch.size(0)

        real_labels = torch.ones(batch_n,  1).to(DEVICE)
        fake_labels = torch.zeros(batch_n, 1).to(DEVICE)

        # ── Train Discriminator ──────────────────────────────────────────────
        opt_D.zero_grad()

        sr_batch      = G(lr_batch).detach()   # detach so G doesn't get D grads
        d_real        = D(hr_batch)
        d_fake        = D(sr_batch)

        d_loss_real   = adv_loss(d_real, real_labels)
        d_loss_fake   = adv_loss(d_fake, fake_labels)
        d_loss        = (d_loss_real + d_loss_fake) / 2

        d_loss.backward()
        opt_D.step()

        # ── Train Generator ──────────────────────────────────────────────────
        opt_G.zero_grad()

        sr_batch      = G(lr_batch)
        d_fake_for_g  = D(sr_batch)

        g_pixel  = pixel_loss(sr_batch, hr_batch)
        g_adv    = adv_loss(d_fake_for_g, real_labels)   # fool discriminator
        g_tv     = tv_loss(sr_batch)
        g_loss   = g_pixel + ADV_WEIGHT * g_adv + g_tv

        g_loss.backward()
        opt_G.step()

        epoch_g_loss += g_loss.item()
        epoch_d_loss += d_loss.item()

    epoch_g_loss /= len(train_loader)
    epoch_d_loss /= len(train_loader)

    # ── Validation (pixel loss only) ─────────────────────────────────────────
    G.eval()
    val_loss = 0.0
    with torch.no_grad():
        for lr_batch, hr_batch in val_loader:
            lr_batch = lr_batch.to(DEVICE)
            hr_batch = hr_batch.to(DEVICE)
            sr_batch = G(lr_batch)
            val_loss += pixel_loss(sr_batch, hr_batch).item()
    val_loss /= len(val_loader)

    print(f"Epoch {epoch:03d}/{EPOCHS} | "
          f"G_loss={epoch_g_loss:.6f} | "
          f"D_loss={epoch_d_loss:.6f} | "
          f"Val={val_loss:.6f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(G.state_dict(), "model_srgan.pth")
        print(f"  ✓ Best SRGAN saved")

print(f"\nDone. Best val loss: {best_val_loss:.6f}")
print("Saved: model_srgan.pth")