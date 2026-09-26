# -*- coding: utf-8 -*-
"""
Draw the network architecture diagrams (no experiment results required; runs
locally or on a server):
    output/figures/arch_liteyolo.png       LiteYOLO+ overall architecture
    output/figures/arch_lightattention.png LightAttention architecture

Usage:
    python scripts/draw_arch.py

Note:
  - Output size and resolution match figures.py (dpi=200) for consistent layout.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["axes.unicode_minus"] = False

# Colors (light fill, dark edge, print friendly)
C_NEUTRAL = "#e8eef7"
C_EDGE = "#2f5d8a"
C_HILITE = "#fde7d6"
C_EDGE_H = "#b35309"
C_TEXT = "#1a1a1a"


def _box(ax, x, y, w, h, text, fc=C_NEUTRAL, ec=C_EDGE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
        linewidth=1.1, facecolor=fc, edgecolor=ec, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=C_TEXT, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def _arrow(ax, x1, y1, x2, y2, color=C_EDGE, lw=1.2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0))


def draw_arch_liteyolo(out_path):
    """LiteYOLO+ overall architecture: backbone (C2fDW) -> neck -> LightAttention -> detection head."""
    fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=200)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    bh, by = 1.5, 3.0                      # height and bottom edge of the main flow boxes
    _box(ax, 0.25, by, 2.0, bh,
         "Input\n640×640×3")
    _box(ax, 2.95, by, 3.9, bh,
         "Backbone\nConv / C2fDW×4 / SPPF", fc=C_HILITE, ec=C_EDGE_H)
    _box(ax, 7.55, by, 3.0, bh,
         "Neck\nFPN + PAN (C2f)")
    _box(ax, 11.25, by, 2.7, bh,
         "LightAttention×3\nP3 / P4 / P5", fc=C_HILITE, ec=C_EDGE_H)
    _box(ax, 14.65, by, 1.15, bh,
         "Head\nDetect")

    ymid = by + bh / 2
    for x1, x2 in ((2.25, 2.95), (6.85, 7.55), (10.55, 11.25), (13.95, 14.65)):
        _arrow(ax, x1, ymid, x2, ymid)

    ax.text(0.25, 1.75,
            "Orange = proposed changes: C2f in the backbone is replaced by a\n"
            "depthwise-separable variant; a lightweight attention is inserted at the\n"
            "end of the three neck branches.",
            ha="left", va="center", fontsize=7.6, color="#444444", linespacing=1.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[figure] {out_path}")


def draw_arch_lightattention(out_path):
    """LightAttention architecture: channel gate followed by spatial gate."""
    fig, ax = plt.subplots(figsize=(6.6, 7.4), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11.2)
    ax.axis("off")

    cx, bw = 2.6, 4.8                      # center and width of the main column
    bh = 1.05

    _box(ax, cx, 9.8, bw, bh,
         "Input X: (C, H, W)", bold=True)
    _arrow(ax, cx + bw / 2, 9.8, cx + bw / 2, 9.05)

    _box(ax, cx, 7.9, bw, 1.15,
         "Channel branch: GAP → 1×1 grouped conv → ReLU\n→ 1×1 grouped conv → Sigmoid",
         fs=8)
    _arrow(ax, cx + bw / 2, 7.9, cx + bw / 2, 7.15)

    _box(ax, cx, 6.55, bw, 0.6,
         "channel weight W_c")
    _arrow(ax, cx + bw / 2, 6.55, cx + bw / 2, 5.85)

    ax.add_patch(plt.Circle((cx + bw / 2, 5.5), 0.34, facecolor="#ffffff",
                            edgecolor=C_EDGE, linewidth=1.1, zorder=2))
    ax.text(cx + bw / 2, 5.5, "×", ha="center", va="center", fontsize=13,
            color=C_EDGE, zorder=3)
    ax.text(cx + bw + 0.25, 5.5, "X ⊗ W_c",
            ha="left", va="center", fontsize=8.5, color="#444444")
    _arrow(ax, cx + bw / 2, 5.16, cx + bw / 2, 4.6)

    _box(ax, cx, 3.45, bw, 1.15,
         "Spatial branch: channel-mean → 7×1 conv + 1×7 conv\n→ add → Sigmoid",
         fs=8)
    _arrow(ax, cx + bw / 2, 3.45, cx + bw / 2, 2.75)

    _box(ax, cx, 2.15, bw, 0.6,
         "spatial weight W_s")
    _arrow(ax, cx + bw / 2, 2.15, cx + bw / 2, 1.55)

    ax.add_patch(plt.Circle((cx + bw / 2, 1.2), 0.34, facecolor="#ffffff",
                            edgecolor=C_EDGE, linewidth=1.1, zorder=2))
    ax.text(cx + bw / 2, 1.2, "×", ha="center", va="center", fontsize=13,
            color=C_EDGE, zorder=3)
    ax.text(cx + bw + 0.25, 1.2, "output = X ⊗ W_c ⊗ W_s",
            ha="left", va="center", fontsize=8.5, color="#444444")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[figure] {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("output", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    draw_arch_liteyolo(os.path.join(args.out, "arch_liteyolo.png"))
    draw_arch_lightattention(os.path.join(args.out, "arch_lightattention.png"))
    print(f"\nArchitecture diagrams written to: {args.out}")


if __name__ == "__main__":
    main()