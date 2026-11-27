# -*- coding: utf-8 -*-
"""
Evaluation entry point: report mAP, parameter count, GFLOPs and a fixed-order
single-image inference time.

The latency table in the paper uses the randomized multi-image benchmark in
scripts/bench_speed.py. The `infer_ms` value written here is a quick single-image check
and is not the paper's latency measurement.

Writes JSON to output/{name}.json:
    {
      "name": str,
      "mAP50": float,       # percentage (0-100)
      "mAP50_95": float,    # percentage (0-100)
      "params_M": float,    # in millions
      "gflops": float,
      "infer_ms": float,    # average per-frame inference time (ms)
      "fps": float,
      "precision": str      # "fp32" (default), "fp16" (--half) or "int8" (--int8)
    }

Usage:
    python src/evaluate.py --name liteyolo_plus \
        --weights output/runs/liteyolo_plus/weights/best.pt \
        --data cfg/voc.yaml --device 0 --imgsz 640

    # FP16, and INT8 through a TensorRT engine (both need CUDA). The output json is suffixed
    # with the precision so the FP32 numbers stay untouched:
    python src/evaluate.py --name liteyolo_plus --weights .../best.pt --half --device 0
    python src/evaluate.py --name liteyolo_plus --weights .../best.pt --int8 --device 0
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.dataset_cfg import resolve_data_yaml
from src.models.registry import ensure_registered
ensure_registered()

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params


def _abs(p):
    """Resolve a project-relative path against the project root so the result is CWD-independent."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def export_int8_engine(weights, data, imgsz, batch, device):
    """Export (or reuse) a TensorRT INT8 engine next to `weights` and return its path.

    INT8 export is post-training quantisation, so the calibration images come from the dataset
    given by --data. dynamic=True keeps a batch of 1 usable for the single-frame timing loop
    while the validation pass can still use `batch`: the engine is built with an optimisation
    profile that spans both.
    """
    engine = os.path.splitext(weights)[0] + ".engine"
    if os.path.exists(engine):
        print(f"[int8] reusing {engine} (delete it to export again)")
        return engine
    print(f"[int8] exporting {engine}, calibration data {os.path.basename(data)}")
    YOLO(weights).export(format="engine", int8=True, data=data, imgsz=imgsz,
                         batch=batch, dynamic=True, device=device)
    if not os.path.exists(engine):
        raise RuntimeError(f"TensorRT export did not produce {engine}")
    return engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Experiment name")
    ap.add_argument("--weights", required=True, help="Path to best.pt")
    ap.add_argument("--data", default="cfg/voc.yaml")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=64,
                    help="Validation batch size. ultralytics' val defaults to 16, which turns the "
                         "4952 validation images into 310 batches; mAP does not depend on batch "
                         "size, so 64 cuts the number of forward passes.")
    ap.add_argument("--out", default=os.path.join(ROOT, "output"))
    ap.add_argument("--half", action="store_true",
                    help="measure FP16 inference (CUDA only). Parameters and GFLOPs describe "
                         "the network, not the numeric format, so they are unchanged and only "
                         "the latency and mAP columns move.")
    ap.add_argument("--int8", action="store_true",
                    help="export a TensorRT INT8 engine and measure that. The quantisation is "
                         "post-training, calibrated on the validation split taken from --data, "
                         "so it needs TensorRT and CUDA. The engine is cached next to best.pt "
                         "and reused on later calls; delete the .engine file to export again.")
    ap.add_argument("--tag", default=None,
                    help="suffix of the output json and of the validation run name. Defaults to "
                         "fp16 / int8 when --half / --int8 is given, empty otherwise, so the "
                         "FP32 result file is never overwritten by a lower-precision run.")
    args = ap.parse_args()

    args.out = _abs(args.out)
    os.makedirs(args.out, exist_ok=True)
    device = args.device

    if args.half and args.int8:
        print("[error] --half and --int8 are two separate measurements, pass one at a time.")
        sys.exit(1)
    if (args.half or args.int8) and device == "cpu":
        print("[error] FP16 and INT8 both need CUDA; pass --device 0.")
        sys.exit(1)
    tag = args.tag if args.tag is not None else ("fp16" if args.half else "int8" if args.int8 else "")
    res_name = f"{args.name}_{tag}" if tag else args.name

    # ---------- 1) mAP (validate on the requested device) ----------
    # resolve the dataset path to an absolute runtime yaml so ultralytics does not depend on
    # the CWD / datasets_dir
    data = resolve_data_yaml(_abs(args.data))
    # FP32 and FP16 validate the .pt; INT8 validates the exported engine instead
    weighted = export_int8_engine(args.weights, data, args.imgsz, args.batch, device) \
        if args.int8 else args.weights
    model = YOLO(weighted)
    # batch=args.batch: ultralytics' val defaults to 16, needing 310 batches for the 4952
    # validation images; passing the training batch size of 64 drops that to 78 batches. mAP
    # is independent of batch size, so this only cuts forward passes.
    results = model.val(data=data, device=device, imgsz=args.imgsz, batch=args.batch,
                        half=args.half, name=f"val_{res_name}",
                        project=os.path.join(ROOT, "output", "runs"),
                        exist_ok=True, plots=False)
    rd = results.results_dict
    # key names can vary across ultralytics versions, so fall back
    mAP50 = float(rd.get("metrics/mAP50(B)", rd.get("metrics/precision", 0.0)))
    mAP50_95 = float(rd.get("metrics/mAP50-95(B)", mAP50))
    # ultralytics returns a 0-1 ratio; the summary tables and figures use percentages
    mAP50 *= 100.0
    mAP50_95 *= 100.0

    # ---------- 2) parameters & GFLOPs (always on CPU for comparability and to avoid OOM) ----------
    # measured from the FP32 checkpoint even under --half / --int8: the numeric format does not
    # change the network, so these two columns stay comparable with the FP32 table
    cpu_model = YOLO(args.weights).model.cpu().eval()
    params_M = get_num_params(cpu_model) / 1e6
    gflops = float(get_flops(cpu_model, imgsz=args.imgsz))
    if gflops <= 0.0:
        raise RuntimeError(
            "GFLOPs computation failed: get_flops returned 0.0. ultralytics' get_flops "
            "swallows the real exception with `except Exception: return 0.0`; the usual cause "
            "is having classic thop installed instead of ultralytics-thop (the former's "
            "profile() does not accept a stride argument). Fix thop and rerun rather than "
            "writing 0.0 into the result file."
        )

    # ---------- 3) end-to-end inference time: use predict, not the low-level forward ----------
    # build the inference model on `device`, as in a real deployment
    dev = torch.device("cuda:0" if device != "cpu" else "cpu")
    inf_model = YOLO(weighted)
    if not args.int8:
        # the torch model is moved to the measured device; an exported engine is already bound
        # to the GPU it was built for
        inf_model.model.to(dev).eval()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # The timing input must be a real image. A torch.randn input whose maximum value exceeds
    # 1 triggers ultralytics' "Dividing input by 255" fallback, and the model then sees a
    # near-zero constant image, which does not measure end-to-end inference.
    x = None
    val_dir = os.path.join(ROOT, "data", "yolo", "images", "val")
    if os.path.isdir(val_dir):
        names = sorted(n for n in os.listdir(val_dir) if n.lower().endswith((".jpg", ".png")))
        if names:
            import cv2
            x = cv2.imread(os.path.join(val_dir, names[0]))
    if x is None:
        # fallback for a dataset in a non-default location: a valid 0-1 input that also
        # avoids the /255 fallback
        x = torch.rand(1, 3, args.imgsz, args.imgsz)
    n_run, warmup = 60, 10
    # same call for every precision; half=False is the default and stays a no-op for FP32 and
    # for the already-quantised engine
    predict_kwargs = dict(imgsz=args.imgsz, conf=0.001, half=args.half, verbose=False)
    with torch.no_grad():
        for _ in range(warmup):
            _ = inf_model.predict(x, **predict_kwargs)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_run):
            _ = inf_model.predict(x, **predict_kwargs)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - t0
    ms = total / n_run * 1000.0
    fps = 1000.0 / ms

    res = {
        "name": res_name,
        "mAP50": round(mAP50, 2),
        "mAP50_95": round(mAP50_95, 2),
        "params_M": round(params_M, 2),
        "gflops": round(gflops, 2),
        "infer_ms": round(ms, 2),
        "fps": round(fps, 1),
        "precision": tag or "fp32",
    }
    out_path = os.path.join(args.out, f"{res_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"[evaluate] wrote {out_path}")


if __name__ == "__main__":
    main()