"""Classical U-Net (Ronneberger 2015), implemented from scratch.

Encoder: 4 downsamplings with double-conv blocks.
Bottleneck: double conv.
Decoder: 4 upsamplings with skip connections + double conv.
Output: 1x1 conv to `n_classes` logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # transpose-conv upsample
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # handle odd spatial dims from input padding
        dy = skip.shape[-2] - x.shape[-2]
        dx = skip.shape[-1] - x.shape[-1]
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, n_classes: int = 1, base_ch: int = 64):
        super().__init__()
        c = base_ch
        self.inc = DoubleConv(in_ch, c)
        self.d1 = Down(c,     c * 2)
        self.d2 = Down(c * 2, c * 4)
        self.d3 = Down(c * 4, c * 8)
        self.d4 = Down(c * 8, c * 16)
        self.u1 = Up(c * 16, c * 8)
        self.u2 = Up(c * 8,  c * 4)
        self.u3 = Up(c * 4,  c * 2)
        self.u4 = Up(c * 2,  c)
        self.outc = nn.Conv2d(c, n_classes, kernel_size=1)

    def forward(self, x):
        x0 = self.inc(x)
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        x4 = self.d4(x3)
        x = self.u1(x4, x3)
        x = self.u2(x,  x2)
        x = self.u3(x,  x1)
        x = self.u4(x,  x0)
        return self.outc(x)


# ---------- losses ----------

def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss for binary segmentation. logits: [B,1,H,W], target: [B,1,H,W] in {0,1}."""
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * target).sum(dims)
    denom = probs.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * dice_loss(logits, target) + 0.5 * F.binary_cross_entropy_with_logits(logits, target)
