import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + 0.1 * self.conv2(F.relu(self.conv1(x)))


class EDSR(nn.Module):
    def __init__(self, ch=64, n_blocks=16):
        super().__init__()
        self.head = nn.Conv2d(3, ch, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(n_blocks)],
                                  nn.Conv2d(ch, ch, 3, padding=1))
        self.upsample = nn.Sequential(
            nn.Conv2d(ch, ch * 4, 3, padding=1), nn.PixelShuffle(2),
            nn.Conv2d(ch, ch * 4, 3, padding=1), nn.PixelShuffle(2),
        )
        self.tail = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)
        f = self.head(x)
        f = f + self.body(f)
        return base + self.tail(self.upsample(f))