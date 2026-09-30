# -*- coding: utf-8 -*-
"""
Operator-level breakdown of the end-to-end per-frame latency.

LiteYOLO+ cuts parameters and GFLOPs but is measured to be slower than the baseline, and
FLOPs alone cannot explain that. This script attributes the GPU time of an inference pass to
groups of operators (convolution, normalisation, activation, pooling, upsampling, concat,
elementwise, memory traffic, non-maximum suppression / post-processing) and, separately,
counts how many of the convolution layers are depthwise, pointwise or standard.

Operators are grouped by their dispatcher op name, which torch.profiler reports verbatim,
rather than by guessing at cuDNN kernel names. The profiled GPU time is reported next to the
wall-clock time of the same sweep, so the host-side share stays visible.

Writes output/prof/{name}.json per model (full sorted op list included) and prints a
cross-model table. `--details NAME` also prints the top operators of one model.

Usage:
    python scripts/profile_ops.py --device 0 --frames 20
    python scripts/profile_ops.py --details liteyolo_plus
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# custom modules must be registered before a checkpoint can be loaded
from src.models.registry import ensure_registered  # noqa: E402

ensure_registered()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.profiler  # noqa: E402  (not re-exported by `import torch` on every version)
from ultralytics import YOLO  # noqa: E402

DEFAULT_NAMES = [
    "yolov8n_base", "yolov8n_dwconv", "yolov8n_att", "yolov8n_ca", "yolov8n_cbam",
    "liteyolo_plus", "yolov8n_dwconv_cbam", "yolov8n_dwconv_ca", "yolov5n",
]

# Ordered: the first pattern found anywhere in the op name wins, so the more specific
# patterns must come first (e.g. cudnn_convolution_add_relu is a convolution, not an add).
GROUPS = [
    ("memory", ("memcpy", "memset")),
    ("nms_postprocess", ("nms", "torchvision::", "nonzero", "topk", "sort",
                         "index_put", "index_select", "gather", "scatter", "where",
                         "masked_fill", "unique")),
    ("convolution", ("conv", "addmm", "linear", "mm", "matmul", "bmm")),
    ("normalisation", ("batch_norm", "instance_norm", "layer_norm", "group_norm")),
    ("activation", ("sigmoid", "relu", "silu", "hardswish", "gelu", "exp", "tanh")),
    ("pooling", ("pool",)),
    ("upsample", ("upsample", "interpolate", "resize")),
    ("concat", ("cat",)),
    ("elementwise", ("mul", "add", "sub", "div", "mean", "sum", "clamp", "neg", "pow")),
]
UNGROUPED = "other"


def _abs(p):
    """Resolve a project-relative path against the project root so the CWD does not matter."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def classify(op_name):
    """Map a dispatcher op name to one of GROUPS (first matching pattern wins)."""
    key = op_name.lower()
    for group, patterns in GROUPS:
        for pat in patterns:
            if pat in key:
                return group
    return UNGROUPED


def self_device_us(evt, use_cuda=True):
    """Self device time of a profiler event in microseconds.

    The attribute was renamed in torch 2.1 (self_cuda_time_total ->
    self_device_time_total); without CUDA the CPU self time is used instead so the grouping
    still works.
    """
    attrs = ("self_device_time_total", "self_cuda_time_total") if use_cuda \
        else ("self_cpu_time_total",)
    for attr in attrs:
        v = getattr(evt, attr, None)
        if v:
            return float(v)
    return 0.0


def count_convs(model):
    """Count depthwise / pointwise / standard nn.Conv2d layers of a built model."""
    dw = pw = std = 0
    for m in model.modules():
        if not isinstance(m, nn.Conv2d):
            continue
        groups = getattr(m, "groups", 1)
        ksize = m.kernel_size[0] * m.kernel_size[1]
        if ksize == 1:
            pw += 1
        elif groups > 1 and groups == m.in_channels and m.out_channels % groups == 0:
            dw += 1
        else:
            std += 1
    return {"depthwise": dw, "pointwise": pw, "standard": std}


def load_frames(val_dir, limit):
    import cv2
    if not os.path.isdir(val_dir):
        return []
    names = sorted(n for n in os.listdir(val_dir) if n.lower().endswith((".jpg", ".png")))
    frames = []
    for n in names[:limit]:
        im = cv2.imread(os.path.join(val_dir, n))
        if im is not None:
            frames.append(im)
    return frames


def profile_model(model, frames, imgsz, conf, use_cuda):
    """Run the profiler over one sweep and return (categories, ops, wall_ms)."""
    acts = [torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU] \
        if use_cuda else [torch.profiler.ProfilerActivity.CPU]

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.profiler.profile(activities=acts) as prof:
        with torch.no_grad():
            for im in frames:
                model.predict(im, imgsz=imgsz, conf=conf, verbose=False)
    if use_cuda:
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) / len(frames) * 1000.0

    per_frame = float(len(frames))
    cats = {}
    ops = []
    total_us = 0.0
    for evt in prof.key_averages():
        us = self_device_us(evt, use_cuda)
        if us <= 0.0:
            continue
        group = classify(evt.key)
        cats[group] = cats.get(group, 0.0) + us
        total_us += us
        ops.append({
            "op": evt.key,
            "group": group,
            "ms_per_frame": round(us / per_frame / 1000.0, 4),
            "calls_per_frame": round(evt.count / per_frame, 1),
        })
    ops.sort(key=lambda d: -d["ms_per_frame"])

    cats_ms = {k: round(v / per_frame / 1000.0, 4) for k, v in cats.items()}
    return cats_ms, ops, wall_ms, total_us / per_frame / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=None,
                    help="comma separated experiment names; defaults to the full model set")
    ap.add_argument("--details", default=None, help="print the top operators of this model")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--val-dir", default=os.path.join(ROOT, "data", "yolo", "images", "val"))
    ap.add_argument("--frames", type=int, default=20, help="images profiled per model")
    ap.add_argument("--top", type=int, default=15, help="operator rows printed by --details")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="0")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "output"))
    args = ap.parse_args()

    names = args.names.split(",") if args.names else list(DEFAULT_NAMES)
    names = [n.strip() for n in names if n.strip()]

    frames = load_frames(_abs(args.val_dir), args.frames)
    if not frames:
        print(f"[error] no validation images found under {args.val_dir}; "
              f"run scripts/prepare_voc.py first.")
        sys.exit(1)

    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    dev = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    if use_cuda:
        print(f"[profile] GPU: {torch.cuda.get_device_name(dev)}")
    else:
        print("[profile] CUDA unavailable, profiling CPU operators only")

    prof_dir = os.path.join(_abs(args.out), "prof")
    os.makedirs(prof_dir, exist_ok=True)

    rows = []
    for name in names:
        weights = os.path.join(_abs(args.runs_dir), name, "weights", "best.pt")
        if not os.path.exists(weights):
            print(f"[skip] {weights} not found")
            continue
        model = YOLO(weights)
        model.model.to(dev).eval()
        with torch.no_grad():
            for _ in range(args.warmup):
                model.predict(frames[0], imgsz=args.imgsz, conf=args.conf, verbose=False)

        cats, ops, wall_ms, cuda_ms = profile_model(model, frames, args.imgsz, args.conf, use_cuda)
        convs = count_convs(model.model)
        share = (lambda g: round(cats.get(g, 0.0) / cuda_ms * 100.0, 1) if cuda_ms > 0 else 0.0)

        rec = {
            "name": name,
            "device_ms_per_frame": round(cuda_ms, 3),
            "wall_ms_per_frame": round(wall_ms, 3),
            "host_ms_per_frame": round(wall_ms - cuda_ms, 3),
            "categories_ms_per_frame": cats,
            "category_share_pct": {k: share(k) for k, _ in GROUPS + [(UNGROUPED, ())]},
            "conv_layers": convs,
            "top_ops": ops[:40],
        }
        with open(os.path.join(prof_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        rows.append(rec)
        print(f"[profile] {name:<24} device {cuda_ms:6.2f} ms  wall {wall_ms:6.2f} ms")

    if not rows:
        print("[error] no checkpoints found; run scripts/run_exp.py first.")
        sys.exit(1)

    hdr = (f"{'model':<24}{'device(ms)':>11}{'wall(ms)':>10}{'conv%':>8}{'nms%':>7}"
           f"{'other%':>8}{'dw':>5}{'pw':>5}{'std':>5}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        sh = r["category_share_pct"]
        cv = r["conv_layers"]
        print(f"{r['name']:<24}{r['device_ms_per_frame']:>11.2f}{r['wall_ms_per_frame']:>10.2f}"
              f"{sh.get('convolution', 0):>8.1f}{sh.get('nms_postprocess', 0):>7.1f}"
              f"{sh.get(UNGROUPED, 0):>8.1f}{cv['depthwise']:>5}{cv['pointwise']:>5}"
              f"{cv['standard']:>5}")
    print(f"\nWrote {len(rows)} file(s) under {prof_dir}")

    if args.details:
        rec = next((r for r in rows if r["name"] == args.details), None)
        if rec is None:
            print(f"[warn] {args.details} was not profiled, nothing to print")
        else:
            print(f"\nTop operators of {args.details} (ms/frame, GPU):")
            for op in rec["top_ops"][:args.top]:
                print(f"  {op['ms_per_frame']:>8.4f}  x{op['calls_per_frame']:<8} "
                      f"{op['group']:<16}{op['op']}")


if __name__ == "__main__":
    main()