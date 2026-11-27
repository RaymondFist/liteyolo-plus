# -*- coding: utf-8 -*-
"""
One-shot orchestration: train and evaluate the ablation and contrast models in sequence.
    YOLOv8n, +C2fDW, +LightAttention, +Coordinate Attention, +CBAM, LiteYOLO+,
    uniformly scaled YOLOv8n, and YOLOv5n.

Usage:
    python scripts/run_exp.py --epochs 150 --batch 64 --device 0

Options:
    --skip-train    skip training (only re-evaluate the existing best.pt)
    --only base,att run only the given models (comma separated)
    --seeds 1,2     train every experiment once per seed, named <name>_s<seed>
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# (experiment name, model yaml/weights)
EXPERIMENTS = [
    ("yolov8n_base", "cfg/models/yolov8n_base.yaml"),
    ("yolov8n_dwconv", "cfg/models/yolov8n_dwconv.yaml"),
    ("yolov8n_att", "cfg/models/yolov8n_att.yaml"),
    ("yolov8n_ca", "cfg/models/yolov8n_ca.yaml"),      # same-family attention baseline: Coordinate Attention
    ("yolov8n_cbam", "cfg/models/yolov8n_cbam.yaml"),  # same-family attention baseline: CBAM
    ("liteyolo_plus", "cfg/models/liteyolo_plus.yaml"),
    # Uniformly scaled YOLOv8n at LiteYOLO+'s compute budget. The yaml is produced by
    # scripts/scan_scale.py --write cfg/models/yolov8n_scaled.yaml (no training needed there);
    # without this baseline a lower parameter count cannot be attributed to the architecture
    # rather than to plain shrinking.
    ("yolov8n_scaled", "cfg/models/yolov8n_scaled.yaml"),
]
# Extra contrast method: YOLOv5n
# Trained from scratch with the yolov5n.yaml bundled in the ultralytics package
# (scale n = 0.33/0.25). No model uses COCO pretrained weights, so the training
# conditions stay identical across models and no weights need to be downloaded.
CONTRAST = [
    ("yolov5n", "yolov5n.yaml"),
]


def _abs(p):
    """Resolve a project-relative path against the project root so the result does not depend on the caller's CWD."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def run(cmd):
    print(f"\n=== CMD: {' '.join(cmd)} ===")
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="false", choices=["false", "ram", "disk"])
    ap.add_argument("--benchmark", action="store_true",
                    help="enable cudnn.benchmark before training (see src/train.py)")
    ap.add_argument("--data", default="cfg/voc.yaml")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--only", default=None, help="comma separated subset of experiment names")
    ap.add_argument("--seeds", default=None,
                    help="comma separated training seeds, e.g. '0,1,2'. When given, every "
                         "experiment is trained once per seed and named <name>_s<seed>, so the "
                         "repeats sit next to each other and scripts/aggregate_seeds.py can turn "
                         "them into mean +- std and a paired comparison against the baseline. "
                         "This multiplies the training time by the number of seeds.")
    ap.add_argument("--with-v5n", action="store_true",
                    help="also run the YOLOv5n contrast experiment")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [None]

    exps = list(EXPERIMENTS)
    if args.with_v5n:
        exps += CONTRAST
    if args.only:
        keep = {x.strip() for x in args.only.split(",")}
        exps = [e for e in exps if e[0] in keep]

    train_py = os.path.join(ROOT, "src", "train.py")
    eval_py = os.path.join(ROOT, "src", "evaluate.py")
    data = _abs(args.data)

    for name, cfg in exps:
        # one run per seed; without --seeds this is the single <name> run as before
        for seed in seeds:
            run_name = name if seed is None else f"{name}_s{seed}"
            weights = os.path.join(ROOT, "output", "runs", run_name, "weights", "best.pt")
            if not args.skip_train:
                cmd = [sys.executable, train_py,
                       "--config", cfg,
                       "--data", data,
                       "--epochs", str(args.epochs),
                       "--batch", str(args.batch),
                       "--imgsz", str(args.imgsz),
                       "--device", args.device,
                       "--workers", str(args.workers),
                       "--cache", args.cache,
                       "--name", run_name]
                if seed is not None:
                    cmd += ["--seed", str(seed)]
                if args.benchmark:
                    cmd.append("--benchmark")
                run(cmd)
            else:
                print(f"[skip-train] {run_name}")
            if os.path.exists(weights):
                run([sys.executable, eval_py,
                     "--name", run_name,
                     "--weights", weights,
                     "--data", data,
                     "--device", args.device,
                     "--imgsz", str(args.imgsz),
                     "--batch", str(args.batch)])
            else:
                print(f"[warn] {weights} not found, skipping evaluation")

    print("\nAll experiments finished. Run scripts/collect_results.py to aggregate the results"
          + (", and scripts/aggregate_seeds.py for the seed repeats." if args.seeds else "."))


if __name__ == "__main__":
    main()