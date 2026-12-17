"""
srgan.py
========
SRGAN for SAR super-resolution.
Generator uses residual blocks + pixel shuffle upsampling.
Discriminator is a patch discriminator.

Used to compare against SOAN — both trained on same data.
"""

import torch
import torch.nn as nn


# ── GENERATOR ────────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class SRGANGenerator(nn.Module):
    """
    Generator: LR (24x24) → SR (48x48)
    Architecture: head → 8 residual blocks → upsample → tail
    """
    def __init__(self, in_channels=1, n_feats=64, n_blocks=8, scale=2):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, n_feats, 9, padding=4),
            nn.PReLU()
        )

        self.body = nn.Sequential(
            *[ResidualBlock(n_feats) for _ in range(n_blocks)],
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.BatchNorm2d(n_feats)
        )

        # Pixel shuffle upsampling (same as SOAN)
        self.upsample = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * (scale ** 2), 3, padding=1),
            nn.PixelShuffle(scale),
            nn.PReLU()
        )

        self.tail = nn.Conv2d(n_feats, in_channels, 9, padding=4)

    def forward(self, x):
        head = self.head(x)
        body = self.body(head)
        feat = head + body          # long skip connection
        up   = self.upsample(feat)
        out  = self.tail(up)
        return torch.clamp(out, 0.0, 1.0)


# ── DISCRIMINATOR ────────────────────────────────────────────────────────────

class DiscriminatorBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SRGANDiscriminator(nn.Module):
    """
    Patch discriminator: decides if a 48x48 patch is real or generated.
    """
    def __init__(self, in_channels=1):
        super().__init__()

        self.net = nn.Sequential(
            # Initial conv (no BN on first layer)
            nn.Conv2d(in_channels, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            DiscriminatorBlock(64,  64,  stride=2),
            DiscriminatorBlock(64,  128, stride=1),
            DiscriminatorBlock(128, 128, stride=2),
            DiscriminatorBlock(128, 256, stride=1),
            DiscriminatorBlock(256, 256, stride=2),
            DiscriminatorBlock(256, 512, stride=1),
            DiscriminatorBlock(512, 512, stride=2),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)