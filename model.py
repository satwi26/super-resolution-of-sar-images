import torch
import torch.nn as nn

class SimpleSR(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2)  # ×2 upsampling
        )

    def forward(self, x):
        return self.net(x)
