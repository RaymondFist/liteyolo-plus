# -*- coding: utf-8 -*-
"""
CBAM - a clean reimplementation of Convolutional Block Attention Module
(ECCV 2018), used as a comparison baseline.

Original paper: Woo S, Park J, Lee J Y, et al. CBAM: Convolutional Block
Attention Module. ECCV 2018, pp. 3-19.

Like CoordAtt, this is not a modified component of this project. It is the
classic channel+spatial two-branch attention baseline (the closest in structure
to LightAttention), kept so the ablations can compare parameters and compute at
similar accuracy.

Implementation follows the original paper:
  1) channel branch: average and max pooling both go through a shared two-layer
     1x1 MLP, are summed and passed through a sigmoid;
  2) spatial branch: average and max over channels are concatenated into
     (B,2,H,W), fused by a 7x7 convolution and passed through a sigmoid;
  3) output = x * ca * sa (identity channels).
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, c1, reduction=16):
        super().__init__()
        mip = max(c1 // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, mip, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mip, c1, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    """CBAM: identity channels, input and output are both (B, C, H, W)."""

    def __init__(self, c1, reduction=16, k=7):
        super().__init__()
        self.channel = ChannelAttention(c1, reduction)
        self.spatial = SpatialAttention(k)

    def forward(self, x):
        x = x * self.channel(x)
        return x * self.spatial(x)


if __name__ == "__main__":
    m = CBAM(64)
    x = torch.randn(2, 64, 32, 32)
    y = m(x)
    print("CBAM:", tuple(x.shape), "->", tuple(y.shape),
          "| params:", sum(p.numel() for p in m.parameters()))