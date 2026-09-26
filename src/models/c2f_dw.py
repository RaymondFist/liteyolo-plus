# -*- coding: utf-8 -*-
"""
C2fDW - depthwise-separable version of C2f (ablation 1: slim down the C2f
bottleneck with separable convolutions).

YOLOv8 uses the C2f structure by default. Here the smooth convolution inside each
Bottleneck is replaced by a depthwise-separable convolution (3x3 depthwise + 1x1
pointwise), which cuts parameters and compute at the cost of a small accuracy
loss - a trade-off that suits edge deployment.

Note: for compatibility with ultralytics' parse_model (custom modules take the
`else: c2 = ch[f]` branch), this module keeps identity channels (c1 == c2). The
yaml passes n and shortcut explicitly.
"""

import torch
import torch.nn as nn

from ultralytics.nn.modules import Conv


class DWConvUnit(nn.Module):
    """A single depthwise-separable convolution unit (3x3 depthwise + 1x1 pointwise)."""

    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.dw = nn.Conv2d(c1, c1, k, s, k // 2, groups=c1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.act = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)

    def forward(self, x):
        x = self.act(self.bn1(self.dw(x)))
        x = self.bn2(self.pw(x))
        return x


class BottleneckDW(nn.Module):
    """Bottleneck built from separable convolutions, a drop-in replacement for the Bottleneck in C2f."""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = DWConvUnit(c_, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2fDW(nn.Module):
    """Depthwise-separable C2f: n BottleneckDW blocks stacked and concatenated.

    Interface: C2fDW(c1, c2, n, shortcut) with c1 == c2 (identity channels).
    parse_model calls m(*args) for this module directly, so the yaml has to
    supply n as well.
    """

    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5):
        super().__init__()
        assert c1 == c2, "C2fDW requires identity channels (c1 == c2) for parse_model compatibility"
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            BottleneckDW(self.c, self.c, shortcut, e=1.0) for _ in range(n)
        )
        self.n = n

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


if __name__ == "__main__":
    m = C2fDW(64, 64, n=1)
    x = torch.randn(1, 64, 32, 32)
    print("output:", tuple(m(x).shape), "params:", sum(p.numel() for p in m.parameters()))