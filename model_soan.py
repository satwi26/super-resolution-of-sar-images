import torch
import torch.nn as nn
from soan import SOANBlock


class SOAN_SR(nn.Module):
    def __init__(self, num_blocks=8, channels=64):
        super().__init__()

        # Upsampling
        self.upsample = nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False)

        # Head
        self.head = nn.Conv2d(1, channels, 3, padding=1)

        # Body
        self.body = nn.Sequential(
            *[SOANBlock(channels) for _ in range(num_blocks)]
        )

        # Tail
        self.tail = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, x):
        x = self.upsample(x)
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return x
