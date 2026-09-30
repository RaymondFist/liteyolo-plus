# -*- coding: utf-8 -*-
"""
Inference-speed benchmark with a randomised measurement order.

src/evaluate.py times a single validation image 60 times and measures the models in a fixed
order, so any drift of the GPU clock (or of the host load) over the session turns into a
systematic difference between models. This script instead:

  1. times many validation images (--images) rather than repeating one image;
  2. repeats the whole sweep --rounds times and reshuffles the model order in every round;
  3. reports mean, standard deviation, min and max per model, plus the per-round means so
     that drift stays visible instead of being averaged away.

Writes output/speed_bench.json and prints a summary table. The protocol matches
src/evaluate.py (FP32, batch 1, conf 0.001, end-to-end predict including pre- and
post-processing, ultralytics default iou 0.7 and max_det 300), so the numbers are directly
comparable with the ones already reported.

Usage:
    python scripts/bench_speed.py --images 50 --rounds 3 --device 0
    python scripts/bench_speed.py --names yolov8n_base,liteyolo_plus --images 20
"""
import argparse
import json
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

# Models in the paper's ablation / contrast set. Order here only affects the default list;
# the measurement order is reshuffled per round anyway.
DEFAULT_NAMES = [
    "yolov8n_base", "yolov8n_dwconv", "yolov8n_att", "yolov8n_ca", "yolov8n_cbam",
    "liteyolo_plus", "yolov8n_dwconv_cbam", "yolov8n_dwconv_ca", "yolov5n",
]


def _abs(p):
    """Resolve a project-relative path against the project root so the CWD does not matter."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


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


def time_predict(model, imgs, imgsz, conf):
    """Time one sweep over all images and return the mean milliseconds per frame."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for im in imgs:
            model.predict(im, imgsz=imgsz, conf=conf, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / len(imgs) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=None,
                    help="comma separated experiment names; defaults to the full model set")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--val-dir", default=os.path.join(ROOT, "data", "yolo", "images", "val"))
    ap.add_argument("--images", type=int, default=50, help="validation images per sweep")
    ap.add_argument("--rounds", type=int, default=3, help="number of sweeps per model")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="0")
    ap.add_argument("--warmup", type=int, default=10, help="warmup passes on the first image")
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
    print(f"[bench] {len(imgs)} images x {args.rounds} rounds, imgsz={args.imgsz}, "
          f"conf={args.conf}, device={args.device}")

    dev = torch.device(f"cuda:{args.device}" if args.device != "cpu" and torch.cuda.is_available()
                       else "cpu")
    if dev.type == "cuda":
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

    per_round = {name: [] for name in models}
    for rnd in range(args.rounds):
        order = list(models)
        random.Random(args.seed + rnd).shuffle(order)  # decorrelate order from the clock state
        for name in order:
            model = models[name]
            for _ in range(args.warmup if rnd == 0 else 0):
                model.predict(imgs[0], imgsz=args.imgsz, conf=args.conf, verbose=False)
            ms = time_predict(model, imgs, args.imgsz, args.conf)
            per_round[name].append(ms)
            print(f"[bench] round {rnd + 1}/{args.rounds}  {name:<22} {ms:7.2f} ms/frame")

    results = []
    for name, runs in per_round.items():
        mean = statistics.mean(runs)
        sd = statistics.stdev(runs) if len(runs) > 1 else 0.0
        results.append({
            "name": name,
            "rounds": len(runs),
            "mean_ms": round(mean, 2),
            "std_ms": round(sd, 2),
            "min_ms": round(min(runs), 2),
            "max_ms": round(max(runs), 2),
            "fps_mean": round(1000.0 / mean, 1),
            "per_round_ms": [round(x, 2) for x in runs],
        })

    out_dir = _abs(args.out)
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "imgsz": args.imgsz,
        "conf": args.conf,
        "images_per_round": len(imgs),
        "seed": args.seed,
        "note": "end-to-end predict, FP32, batch 1, ultralytics default iou 0.7 / max_det 300",
        "results": results,
    }
    out_path = os.path.join(out_dir, "speed_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    hdr = f"{'model':<24}{'mean(ms)':>10}{'std':>8}{'min':>8}{'max':>8}{'FPS':>8}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:<24}{r['mean_ms']:>10.2f}{r['std_ms']:>8.2f}"
              f"{r['min_ms']:>8.2f}{r['max_ms']:>8.2f}{r['fps_mean']:>8.1f}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()