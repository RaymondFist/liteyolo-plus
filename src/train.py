# -*- coding: utf-8 -*-
"""
Training entry point: train a YOLOv8 detector on VOC from a given model yaml.

Usage:
    python src/train.py --config cfg/models/liteyolo_plus.yaml \
        --data cfg/voc.yaml --epochs 150 --batch 64 --device 0
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# custom modules must be registered before the model is built
from src.dataset_cfg import resolve_data_yaml
from src.models.registry import ensure_registered
ensure_registered()

from ultralytics import YOLO


def _abs(p):
    """Resolve a project-relative path against the project root so the result is CWD-independent."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="Path to the model yaml (project-relative, or an ultralytics built-in "
                         "name such as yolov5n.yaml), or a .pt checkpoint")
    ap.add_argument("--data", default="cfg/voc.yaml", help="Path to the data yaml")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64,
                    help="Per-GPU batch size. ultralytics uses nbs=64 for gradient accumulation: "
                         "batch=32 accumulates 2 steps for an effective batch of 64, while batch=64 "
                         "accumulates 1 step and keeps the same effective batch but processes more "
                         "samples per forward pass, giving better GPU utilisation (the earlier "
                         "batch=32 run peaked at only 6.63G of 32G VRAM).")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="GPU id or 'cpu'")
    ap.add_argument("--workers", type=int, default=8, help="Number of DataLoader workers")
    ap.add_argument("--seed", type=int, default=0,
                    help="Training seed. The single-run ablations keep the default 0; "
                         "scripts/run_exp.py --seeds passes 0,1,2 for the repeat runs and puts "
                         "the seed into the run name so the repeats stay side by side.")
    ap.add_argument("--cache", default="false", choices=["false", "ram", "disk"],
                    help="Image cache mode. false = re-decode every epoch (measured at under 10% "
                         "of epoch time); ram = decode once into memory (needs roughly 8-10GB "
                         "extra RAM and avoids per-epoch JPEG decoding)")
    ap.add_argument("--name", default=None, help="Experiment name (overrides the yaml file name)")
    ap.add_argument("--resume", action="store_true", help="Resume from the last checkpoint")
    ap.add_argument("--benchmark", action="store_true",
                    help="Enable torch.backends.cudnn.benchmark. With a fixed 640x640 input cuDNN "
                         "benchmarks and picks the fastest convolution algorithm, which can raise "
                         "throughput; ultralytics 8.4.159 leaves it off by default because of "
                         "AutoBatch. In this project enabling it gave no speedup and longer "
                         "inference, so it stays off by default.")
    args = ap.parse_args()

    # ultralytics accepts False / "ram" / "disk" for cache; the string "false" is truthy, so convert
    cache = False if args.cache == "false" else args.cache

    # config can be one of three things:
    #   1) a model yaml inside the project (e.g. cfg/models/liteyolo_plus.yaml)
    #      -> resolved to an absolute path so the run is independent of the CWD;
    #   2) a built-in ultralytics config name (e.g. yolov5n.yaml)
    #      -> left as-is for ultralytics to look up;
    #   3) a pretrained checkpoint name (.pt)
    #      -> left as-is so ultralytics handles the download and caching.
    cfg_raw = args.config
    ext = os.path.splitext(cfg_raw)[1].lower()
    if ext != ".pt" and os.path.exists(_abs(cfg_raw)):
        cfg = _abs(cfg_raw)
    else:
        cfg = cfg_raw
    # ultralytics resolves a relative `path` against the CWD / global datasets_dir (see
    # src/dataset_cfg.py), so write an absolute runtime yaml first to make dataset lookup
    # independent of the launch directory.
    data = resolve_data_yaml(_abs(args.data))
    name = args.name or os.path.splitext(os.path.basename(cfg_raw))[0]

    runs_dir = os.path.join(ROOT, "output", "runs")
    seq_args = dict(
        data=data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        cache=cache,
        # Seed for every random source ultralytics controls (weight initialisation, dataloader
        # shuffling, augmentation). deterministic=True is already ultralytics' default; it is
        # repeated here because repeat runs with different seeds are only comparable if nothing
        # else in the workflow is left to chance.
        seed=args.seed,
        deterministic=True,
        # plots=False: skip rendering the confusion matrix, PR curves and val_batch previews
        # for the validation set at the end of training. All figures come from
        # scripts/figures.py and scripts/draw_arch.py, and producing them would mean another
        # full pass over the 4952 validation images.
        plots=False,
        # Training protocol pinned explicitly (SGD / momentum 0.937 / lr 0.01 / weight decay
        # 0.0005 / linear warmup + cosine annealing):
        #   with optimizer unset ultralytics defaults to 'auto', which picks an optimizer from
        #   model size and iteration count. On this dataset it chose MuSGD(lr=0.01, momentum=0.9)
        #   and ignored lr0 and momentum; because the choice also varies with the iteration
        #   count, different models could end up with different optimizers and break the
        #   "identical training config for every model" premise. SGD is set explicitly here.
        #   cos_lr defaults to false (linear decay); cosine annealing is enabled.
        optimizer="SGD",
        cos_lr=True,
        name=name,
        project=runs_dir,
        exist_ok=True,
    )
    if args.benchmark:
        # cuDNN benchmarks the convolution algorithms (the input is always imgsz x imgsz and
        # the batch is fixed here, so the candidate set is stable).
        torch.backends.cudnn.benchmark = True

    if args.resume:
        # resuming must load last.pt instead of starting over from the yaml
        last_pt = os.path.join(runs_dir, name, "weights", "last.pt")
        if not os.path.exists(last_pt):
            print(f"[error] checkpoint {last_pt} not found, cannot resume.")
            sys.exit(1)
        seq_args["resume"] = last_pt
        model = YOLO(last_pt)
    else:
        # config may be a model yaml or a pretrained checkpoint (.pt)
        model = YOLO(cfg)
    model.train(**seq_args)

    print(f"[train] done, output directory {os.path.join(runs_dir, name)}")


if __name__ == "__main__":
    main()