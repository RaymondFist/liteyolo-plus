# -*- coding: utf-8 -*-
"""
CoordAtt - a clean reimplementation of Coordinate Attention (CVPR 2021), used as
an attention comparison baseline.

Original paper: Hou Q, Zhou D, Feng J. Coordinate Attention for Efficient Mobile
Network Design. CVPR 2021, pp. 13713-13722.

This is not a modified component of this project; it is the same-family attention
baseline for the ablation, which answers whether LightAttention is actually
cheaper in parameters and compute than a mainstream lightweight attention.
Implementation follows the original paper:
  1) 1-D global average pooling along width and height gives (B,C,H,1) and (B,C,1,W);
  2) the two are concatenated along the spatial dim, reduced by a 1x1 convolution
     and activated;
  3) two 1x1 convolutions restore the original channel count and a sigmoid gives
     the direction-aware weights a_h and a_w;
  4) output = x * a_h * a_w (identity channels, feature map size unchanged).
"""

import torch
import torch.nn as nn


class CoordAtt(nn.Module):
    """Coordinate Attention: identity channels, input and output are both (B, C, H, W)."""

    def __init__(self, c1, reduction=32):
        super().__init__()
        c2 = c1  # identity output, matching ultralytics parse_model's custom-module branch
        mip = max(8, c1 // reduction)

        self.conv1 = nn.Conv2d(c1, mip, 1, 1, 0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)

        self.conv_h = nn.Conv2d(mip, c2, 1, 1, 0)
        self.conv_w = nn.Conv2d(mip, c2, 1, 1, 0)

    def forward(self, x):
        identity = x
        b, c, h, w = x.size()

        # direction-aware 1-D pooling: aggregate along H and W separately
        x_h = nn.functional.adaptive_avg_pool2d(x, (h, 1))   # (B,C,H,1)
        x_w = nn.functional.adaptive_avg_pool2d(x, (1, w))   # (B,C,1,W)
        x_w = x_w.permute(0, 1, 3, 2)                        # (B,C,W,1)

        y = torch.cat([x_h, x_w], dim=2)                     # (B,C,H+W,1)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)                        # (B,C,1,W)

        a_h = self.conv_h(x_h).sigmoid()                     # (B,C,H,1)
        a_w = self.conv_w(x_w).sigmoid()                     # (B,C,1,W)
        return identity * a_h * a_w


if __name__ == "__main__":
    m = CoordAtt(64)
    x = torch.randn(2, 64, 32, 32)
    y = m(x)
    print("CoordAtt:", tuple(x.shape), "->", tuple(y.shape),
          "| params:", sum(p.numel() for p in m.parameters()))