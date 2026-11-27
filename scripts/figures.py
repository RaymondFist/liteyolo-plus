# -*- coding: utf-8 -*-
"""
Build comparison figures from the experiment results:
    figures/mAP50_comparison.png     mAP@0.5 per model (ablation + contrast)
    figures/mAP50_delta.png          mAP@0.5 relative to the YOLOv8n baseline
    figures/params_gflops.png        params vs GFLOPs, dual axis
    figures/inference_speed.png      inference time and FPS
    figures/train_curves/{name}.png  training curves per model (mAP and train/val losses)

Inputs:
    output/paper_table.json         three-seed accuracy and benchmark latency (preferred)
    output/result_summary.json      seed-0 single-run summary (fallback)
    output/runs/<name>/results.csv  training curves (written by ultralytics)

Usage:
    python scripts/figures.py                      # write every figure to output/figures
    python scripts/figures.py --models base,att    # only plot the given model curves
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Display names and colors per model
LABELS = {
    "yolov5n": "YOLOv5n",
    "yolov8n_base": "YOLOv8n",
    "yolov8n_dwconv": "+DWConv",
    "yolov8n_att": "+LightAtt",
    "yolov8n_ca": "+CA",
    "yolov8n_cbam": "+CBAM",
    "liteyolo_plus": "LiteYOLO+",
    "yolov8n_scaled": "YOLOv8n-Scaled",
}
COLORS = {
    "yolov5n": "#9aa0a6",
    "yolov8n_base": "#2f7ed8",
    "yolov8n_dwconv": "#8dbb31",
    "yolov8n_att": "#ff7f0e",
    "yolov8n_ca": "#7b5ea7",
    "yolov8n_cbam": "#b07aa1",
    "liteyolo_plus": "#c62828",
    "yolov8n_scaled": "#4db6ac",
}


def load_summary(out_dir):
    paper = os.path.join(out_dir, "paper_table.json")
    fallback = os.path.join(out_dir, "result_summary.json")
    p = paper if os.path.exists(paper) else fallback
    if not os.path.exists(p):
        print(f"[skip] {paper} and {fallback} not found; run paper_table.py first")
        return {}
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return {d["name"]: d for d in data}


def bar_mAP50(summary, out_fig):
    names, vals, colors = [], [], []
    for n, d in summary.items():
        names.append(LABELS.get(n, n))
        vals.append(d.get("mAP50", 0.0) or 0.0)
        colors.append(COLORS.get(n, "gray"))
    if not names:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    bars = ax.bar(names, vals, color=colors, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_ylim(0, max(vals) * 1.2 if vals else 100)
    ax.tick_params(axis="x", labelsize=8)
    for tick in ax.get_xticklabels():
        tick.set_rotation(20)
        tick.set_ha("right")
        tick.set_rotation_mode("anchor")
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"[figure] {out_fig}")


def bar_mAP50_delta(summary, out_fig):
    """Horizontal bars of each model's mAP@0.5 minus the YOLOv8n baseline."""
    base = summary.get("yolov8n_base")
    if not base or not base.get("mAP50"):
        print("[skip] no yolov8n_base entry in the summary")
        return
    ref = base["mAP50"]
    import numpy as np
    names, deltas, colors = [], [], []
    for n, d in summary.items():
        if not d.get("mAP50"):
            continue
        names.append(LABELS.get(n, n))
        deltas.append(d["mAP50"] - ref)
        colors.append("#9aa0a6" if n == "yolov8n_base"
                      else ("#c62828" if d["mAP50"] < ref else "#2f7ed8"))
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    bars = ax.barh(y, deltas, color=colors, alpha=0.85)
    for b, v in zip(bars, deltas):
        ax.text(v + (0.08 if v >= 0 else -0.08), b.get_y() + b.get_height() / 2,
                f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="#444444", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    # Pad both ends so the value labels stay inside the axes instead of running into the
    # tick labels on the left.
    lo, hi = min(deltas + [0.0]), max(deltas + [0.0])
    pad = max(0.6, (hi - lo) * 0.25)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(f"mAP@0.5 vs baseline ({ref:.2f}%) / percentage points")
    ax.grid(axis="x", ls="--", alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"[figure] {out_fig}")


def bar_params_flops(summary, out_fig):
    names, params, flops = [], [], []
    for n, d in summary.items():
        names.append(LABELS.get(n, n))
        params.append(d.get("params_M", 0.0) or 0.0)
        flops.append(d.get("gflops", 0.0) or 0.0)
    if not names:
        return
    import numpy as np
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    b1 = ax.bar(x - w / 2, params, w, label="Params (M)", color="#2f7ed8", alpha=0.85)
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, flops, w, label="GFLOPs", color="#c62828", alpha=0.85)
    for b, v in zip(b1, params):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    for b, v in zip(b2, flops):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_ylabel("Params (M)")
    ax2.set_ylabel("GFLOPs")
    # Headroom so the legend and the value labels do not overlap the tallest bars.
    if params:
        ax.set_ylim(0, max(params) * 1.35)
    if flops:
        ax2.set_ylim(0, max(flops) * 1.35)
    ax.grid(axis="y", ls="--", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"[figure] {out_fig}")


def bar_speed(summary, out_fig):
    names, ms, fps = [], [], []
    for n, d in summary.items():
        names.append(LABELS.get(n, n))
        ms.append(d.get("latency_ms", d.get("infer_ms", 0.0)) or 0.0)
        fps.append(d.get("fps", 0.0) or 0.0)
    if not names:
        return
    import numpy as np
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    b1 = ax.bar(x - w / 2, ms, w, label="Inference (ms)", color="#8dbb31", alpha=0.85)
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, fps, w, label="FPS", color="#ff7f0e", alpha=0.85)
    for b, v in zip(b1, ms):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center", fontsize=8)
    for b, v in zip(b2, fps):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_ylabel("Inference (ms)")
    ax2.set_ylabel("FPS")
    # Headroom so the legend and the value labels do not overlap the tallest bars.
    if ms:
        ax.set_ylim(0, max(ms) * 1.35)
    if fps:
        ax2.set_ylim(0, max(fps) * 1.35)
    ax.grid(axis="y", ls="--", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"[figure] {out_fig}")


def train_curve(name, runs_dir, out_fig):
    """Plot the mAP and loss curves from output/runs/<name>/results.csv."""
    rpath = os.path.join(runs_dir, name, "results.csv")
    if not os.path.exists(rpath):
        print(f"[skip] {rpath} not found")
        return False
    # Lazy import so a missing pandas only disables the training curves
    try:
        import pandas as pd
    except ImportError:
        print("[skip] pandas missing, training curves skipped")
        return False
    df = pd.read_csv(rpath)
    # The epoch column name varies across ultralytics versions: older ones prefix
    # it with spaces, 8.4.x uses "epoch". Pass the column data df[col]; passing the
    # column name alone makes matplotlib treat the string as one categorical value,
    # so x has length 1 while y has 150 and plot() raises "shapes (1,) and (150,)".
    epoch_col = "                  epoch" if "                  epoch" in df else df.columns[
        df.columns.str.contains("epoch")][0]
    epoch = df[epoch_col]
    map_col = [c for c in df.columns if "metrics/mAP50(B)" in c]

    # results.csv carries train/* and val/* losses; select by prefix so the right-hand
    # subplot shows all four curves instead of only the two training losses.
    def _loss(split, kind):
        return [c for c in df.columns if c.strip().startswith(f"{split}/")
                and c.strip().endswith(f"{kind}_loss")]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)
    ax = axes[0]
    if map_col:
        m = df[map_col[0]]
        ax.plot(epoch, m, color=COLORS.get(name, "#2f7ed8"))
        # The dashed line marks the last logged epoch (results.csv). The value quoted in
        # the paper is the best.pt re-validation, so the two differ slightly.
        ax.axhline(m.iloc[-1], ls="--", lw=1.0, color="#888888")
        ax.text(len(epoch) * 0.62, m.iloc[-1] + 0.004,
                f"last epoch {m.iloc[-1] * 100:.2f}%", fontsize=8, color="#555555")
        ax.set_title(f"{LABELS.get(name, name)} mAP@0.5")
        ax.set_xlabel("epoch")
        ax.set_ylabel("mAP@0.5")
        ax.grid(ls="--", alpha=0.4)
    ax2 = axes[1]
    for split, style in (("train", "-"), ("val", "--")):
        for kind, color in (("cls", "#1f77b4"), ("box", "#ff7f0e")):
            cols = _loss(split, kind)
            if cols:
                ax2.plot(epoch, df[cols[0]], style, color=color, lw=1.2,
                         label=f"{split}/{kind}_loss")
    if ax2.lines:
        ax2.set_title(f"{LABELS.get(name, name)} training and validation loss")
        ax2.set_xlabel("epoch")
        ax2.set_ylabel("loss")
        ax2.legend(fontsize=8)
        ax2.grid(ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_fig)
    plt.close(fig)
    print(f"[figure] {out_fig}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/figures")
    ap.add_argument("--summary", default="output/paper_table.json")
    ap.add_argument("--runs", default="output/runs")
    ap.add_argument("--models", default=None,
                    help="model names to plot training curves for (comma separated); all by default")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1) summary metric bar charts
    summary = load_summary(os.path.dirname(args.summary))
    bar_mAP50(summary, os.path.join(args.out, "mAP50_comparison.png"))
    bar_mAP50_delta(summary, os.path.join(args.out, "mAP50_delta.png"))
    bar_params_flops(summary, os.path.join(args.out, "params_gflops.png"))
    bar_speed(summary, os.path.join(args.out, "inference_speed.png"))

    # 2) training curves (output/runs/<name>/results.csv)
    curve_dir = os.path.join(args.out, "train_curves")
    os.makedirs(curve_dir, exist_ok=True)
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = list(LABELS.keys())
    for m in models:
        train_curve(m, args.runs, os.path.join(curve_dir, f"{m}.png"))

    print("\nFigures written to: output/figures/*.png")


if __name__ == "__main__":
    main()