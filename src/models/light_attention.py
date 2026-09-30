# -*- coding: utf-8 -*-
"""
LightAttention - lightweight channel and spatial attention fusion.

Goal: strengthen feature representation inside lightweight detectors such as
YOLOv8, trading a small spatial-branch compute footprint for speed on edge
deployments.

The design follows the same channel-then-spatial idea as CBAM/CA and differs
from them in three ways:
  1) the channel branch uses grouped convolutions instead of a two-layer MLP and
     caps the intermediate width at max(C/4, 8);
  2) the spatial branch fuses horizontal and vertical context with two 1-D
     pointwise convolutions (7x1 and 1x7) rather than a 7x7 kernel, cutting
     multiply-adds on high-resolution features;
  3) the output is a plain multiplicative gate (single path) with no residual
     add-back; channel count and feature resolution are unchanged.

The bidirectional 1-D pooling is structurally close to Coordinate Attention;
what differs here is the grouped bottleneck in the channel branch and the smaller
spatial kernel. Under the single training run reported in the paper this module
does not outperform either control: in the CA/CBAM ablations it lands within
0.63 points of them at a slightly higher parameter count, and its compute
advantage stays below the reporting precision of the figures.

Input: (B, C, H, W)  Output: (B, C, H, W)
"""

import torch
import torch.nn as nn


class LightAttention(nn.Module):
    """Lightweight channel and spatial attention fusion module."""

    def __init__(self, c1, k=7, reduction=4):
        """Identity-channel attention: c1 is both input and output channels (neither branch changes it)."""
        super().__init__()
        c2 = c1  # identity output

        # ---- channel branch (grouped convolutions keep the intermediate width small) ----
        mid = max(c2 // reduction, 8)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, mid, 1, groups=2, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c2, 1, groups=2, bias=False),
            nn.Sigmoid(),
        )

        # ---- spatial branch (horizontal + vertical 1-D pointwise fusion, no 7x7 kernel) ----
        self.conv_h = nn.Conv2d(1, 1, (k, 1), padding=(k // 2, 0), bias=False)
        self.conv_v = nn.Conv2d(1, 1, (1, k), padding=(0, k // 2), bias=False)

    def forward(self, x):
        # channel attention
        out = x * self.channel(x)
        # spatial attention: average over channels for a single-channel map, then fuse both directions
        s = out.mean(dim=1, keepdim=True)           # (B,1,H,W)
        s_h = self.conv_h(s)                        # vertical context
        s_v = self.conv_v(s)                        # horizontal context
        sa = (s_h + s_v).sigmoid()                  # (B,1,H,W)
        return out * sa


if __name__ == "__main__":
    # quick self-check
    m = LightAttention(32)
    x = torch.randn(2, 32, 16, 16)
    y = m(x)
    print("input", tuple(x.shape), "->", "output", tuple(y.shape))
    params = sum(p.numel() for p in m.parameters())
    print("params:", params)