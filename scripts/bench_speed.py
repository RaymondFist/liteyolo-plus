# -*- coding: utf-8 -*-
"""
Inference-speed benchmark with a randomised measurement order.

src/evaluate.py times a single validation image 60 times and measures the models in a fixed
order, so any drift of the GPU clock (or of the host load) over the session turns into a
systematic difference between models. This script instead:

  1. times many validation images (--images) rather than repeating one image, and times each
     frame separately so the whole distribution is available (p50/p90/p99, not just a mean);
  2. repeats the whole sweep --rounds times and reshuffles the model order in every round;
  3. discards --warmup-rounds leading sweeps before any statistic is computed, because the
     first round of a cold GPU is systematically slower than the rest;
  4. on top of the end-to-end predict (which includes pre/post-processing and NMS), also times
     the bare model forward pass on a letterboxed tensor, so the NMS-free compute is separated
     from the end-to-end figure.

Writes output/speed_bench.json and prints a summary table. The end-to-end protocol matches
src/evaluate.py (FP32, batch 1, conf 0.001, end-to-end predict including pre- and
post-processing, ultralytics default iou 0.7 and max_det 300), so the two measurements
describe the same inference path.

Usage:
    python scripts/bench_speed.py --images 50 --rounds 3 --device 0
    python scripts/bench_speed.py --names yolov8n_base,liteyolo_plus --images 20 --rounds 5
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# custom modules must be registered before a checkpoint can be loaded
from src.models.registry import ensure_registered  # noqa: E402

ensure_registered()

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

# Models in the paper's ablation / contrast set, in the same order as scripts/collect_results.py
# (the summary-table order). The order here only affects the default list; the measurement order
# is reshuffled per round anyway.
DEFAULT_NAMES = [
    "yolov8n_base", "yolov8n_dwconv", "yolov8n_att", "yolov8n_ca", "yolov8n_cbam",
    "liteyolo_plus", "yolov8n_scaled", "yolov5n",
]


def _abs(p):
    """Resolve a project-relative path against the project root so the CWD does not matter."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def percentile(sorted_values, q):
    """Linear-interpolation percentile of an already-sorted (ascending) list."""
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def load_images(val_dir, limit):
    """Return the first `limit` validation images as BGR arrays (the format predict expects)."""
    import cv2
    if not os.path.isdir(val_dir):
        return []
    names = sorted(n for n in os.listdir(val_dir) if n.lower().endswith((".jpg", ".png")))
    imgs = []
    for n in names[:limit]:
        im = cv2.imread(os.path.join(val_dir, n))
        if im is not None:
            imgs.append(im)
    return imgs


def time_predict_frames(model, imgs, imgsz, conf, use_cuda):
    """Time one predict per frame and return the per-frame milliseconds (ascending not applied)."""
    frames = []
    with torch.no_grad():
        for im in imgs:
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.predict(im, imgsz=imgsz, conf=conf, verbose=False)
            if use_cuda:
                torch.cuda.synchronize()
            frames.append((time.perf_counter() - t0) * 1000.0)
    return frames


def time_forward_ms(model, im, imgsz, device, use_cuda, runs, warmup):
    """Time the bare nn.Module forward pass on a letterboxed tensor (no NMS / post-processing).

    The tensor is built with ultralytics' own LetterBox so the input size and scaling match what
    predict feeds to the network. The channel order does not affect the measured duration (the
    forward pass runs the same operators for the same shape regardless of the pixel values), so
    this isolates the network compute from pre/post-processing and NMS rather than validating
    numerical output.
    """
    import numpy as np
    from ultralytics.data.augment import LetterBox

    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False, stride=32)
    proc = lb(image=im)
    tensor = np.ascontiguousarray(proc.transpose((2, 0, 1))[::-1])
    tensor = torch.from_numpy(tensor).to(device).float() / 255.0
    tensor = tensor[None]  # [1, 3, H, W]

    with torch.no_grad():
        for _ in range(warmup):
            _ = model.model(tensor)
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model.model(tensor)
        if use_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=None,
                    help="comma separated experiment names; defaults to the full model set")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--val-dir", default=os.path.join(ROOT, "data", "yolo", "images", "val"))
    ap.add_argument("--images", type=int, default=50, help="validation images per sweep")
    ap.add_argument("--rounds", type=int, default=3, help="number of timed sweeps per model")
    ap.add_argument("--warmup-rounds", type=int, default=1,
                    help="full sweeps run before timing that are discarded (first-round drift)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="0")
    ap.add_argument("--warmup", type=int, default=10,
                    help="per-model single-image warmup before the first timed sweep")
    ap.add_argument("--forward-runs", type=int, default=50,
                    help="passes timed for the NMS-free forward pass")
    ap.add_argument("--forward-warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="seed of the per-round shuffle")
    ap.add_argument("--out", default=os.path.join(ROOT, "output"))
    args = ap.parse_args()

    names = args.names.split(",") if args.names else list(DEFAULT_NAMES)
    names = [n.strip() for n in names if n.strip()]

    imgs = load_images(_abs(args.val_dir), args.images)
    if not imgs:
        print(f"[error] no validation images found under {args.val_dir}; "
              f"run scripts/prepare_voc.py first.")
        sys.exit(1)
    print(f"[bench] {len(imgs)} images x {args.rounds} timed sweeps "
          f"(+{args.warmup_rounds} discarded), imgsz={args.imgsz}, conf={args.conf}, "
          f"device={args.device}")

    dev = torch.device(f"cuda:{args.device}" if args.device != "cpu" and torch.cuda.is_available()
                       else "cpu")
    use_cuda = dev.type == "cuda"
    if use_cuda:
        print(f"[bench] GPU: {torch.cuda.get_device_name(dev)}")

    # load every model up front so checkpoint loading never falls inside a timed sweep
    models = {}
    for name in names:
        weights = os.path.join(_abs(args.runs_dir), name, "weights", "best.pt")
        if not os.path.exists(weights):
            print(f"[skip] {weights} not found")
            continue
        m = YOLO(weights)
        m.model.to(dev).eval()
        models[name] = m

    if not models:
        print("[error] no checkpoints found; run scripts/run_exp.py first.")
        sys.exit(1)

    total_rounds = args.warmup_rounds + args.rounds
    all_frames = {name: [] for name in models}
    per_round = {name: [] for name in models}
    for rnd in range(total_rounds):
        counted = rnd >= args.warmup_rounds
        order = list(models)
        random.Random(args.seed + rnd).shuffle(order)  # decorrelate order from the clock state
        label = "timed" if counted else "warmup(discard)"
        for name in order:
            model = models[name]
            if rnd == 0:
                for _ in range(args.warmup):
                    model.predict(imgs[0], imgsz=args.imgsz, conf=args.conf, verbose=False)
            frames = time_predict_frames(model, imgs, args.imgsz, args.conf, use_cuda)
            sweep_mean = round(statistics.mean(frames), 2)
            if counted:
                per_round[name].append(sweep_mean)
                all_frames[name].extend(frames)
            print(f"[bench] round {rnd + 1}/{total_rounds} [{label:<14}] "
                  f"{name:<22} {sweep_mean:7.2f} ms/frame")

    results = []
    for name in models:
        frames = all_frames[name]
        mean = statistics.mean(frames)
        sd = statistics.stdev(frames) if len(frames) > 1 else 0.0
        ordered = sorted(frames)
        fwd = time_forward_ms(models[name], imgs[0], args.imgsz, dev, use_cuda,
                              args.forward_runs, args.forward_warmup)
        results.append({
            "name": name,
            "rounds": len(per_round[name]),
            "frames": len(frames),
            "mean_ms": round(mean, 2),
            "std_ms": round(sd, 2),
            "min_ms": round(ordered[0], 2),
            "max_ms": round(ordered[-1], 2),
            "p50_ms": round(percentile(ordered, 0.50), 2),
            "p90_ms": round(percentile(ordered, 0.90), 2),
            "p99_ms": round(percentile(ordered, 0.99), 2),
            "forward_no_nms_ms": round(fwd, 2),
            "overhead_ms": round(mean - fwd, 2),
            "fps_mean": round(1000.0 / mean, 1),
            "per_round_ms": per_round[name],
        })

    out_dir = _abs(args.out)
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if use_cuda else "cpu",
        "imgsz": args.imgsz,
        "conf": args.conf,
        "images_per_round": len(imgs),
        "rounds": args.rounds,
        "warmup_rounds": args.warmup_rounds,
        "forward_runs": args.forward_runs,
        "seed": args.seed,
        "note": "end-to-end predict, FP32, batch 1, ultralytics default iou 0.7 / max_det 300; "
                "per-frame percentiles; forward_no_nms_ms times the bare model forward on a "
                "letterboxed tensor, overhead_ms = mean_ms - forward_no_nms_ms",
        "results": results,
    }
    out_path = os.path.join(out_dir, "speed_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    hdr = (f"{'model':<24}{'mean(ms)':>10}{'std':>8}{'p50':>8}{'p90':>8}{'p99':>8}"
           f"{'fwd(ms)':>9}{'ovh(ms)':>9}{'FPS':>8}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:<24}{r['mean_ms']:>10.2f}{r['std_ms']:>8.2f}{r['p50_ms']:>8.2f}"
              f"{r['p90_ms']:>8.2f}{r['p99_ms']:>8.2f}{r['forward_no_nms_ms']:>9.2f}"
              f"{r['overhead_ms']:>9.2f}{r['fps_mean']:>8.1f}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()