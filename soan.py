import torch
import torch.nn as nn

class SecondOrderAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channels = channels

        # Channel reduction
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape

        # Flatten spatial dimensions
        x_flat = x.view(B, C, -1)   # [B, C, HW]

        # Compute covariance matrix
        mean = x_flat.mean(dim=2, keepdim=True)
        x_centered = x_flat - mean

        cov = torch.bmm(
            x_centered, x_centered.transpose(1, 2)
        ) / (H * W - 1)              # [B, C, C]

        # Global descriptor (second-order statistics)
        cov_mean = cov.mean(dim=2)   # [B, C]

        # Channel attention
        attn = self.fc2(
            self.relu(self.fc1(cov_mean))
        )
        attn = self.sigmoid(attn).view(B, C, 1, 1)

        return x * attn
class SOANBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

        self.attn = SecondOrderAttention(channels)

    def forward(self, x):
        residual = x

        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.attn(out)

        return out + residual
