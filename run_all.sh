#!/usr/bin/env bash
# =============================================================================
# LiteYOLO+ full-pipeline experiment script
# Data download (mirror fallback + checksum) -> VOC preparation -> train/eval -> summary -> figures
#
# Deployment layout (AutoDL) -- self-contained, everything lives inside the project:
#     /root/autodl-tmp/mypro/liteyolo-plus/
#       |-- data/datasets/VOC/    VOC source data (.tar and VOCdevkit)
#       |-- data/yolo/            YOLO-format data (generated)
#       |-- output/               results/runs/figures
#       |-- src/  scripts/  cfg/
#
# Usage:
#   bash run_all.sh                # full run (150 epochs / batch 64 by default, includes the YOLOv5n baseline)
#   bash run_all.sh --epochs 100 --batch 128 --device 0 --skip-download
#   bash run_all.sh --workers 6 --cache ram       # set DataLoader worker count / enable in-memory image cache
#   bash run_all.sh --jobs 10                     # set parallelism for VOC->YOLO preparation
#   bash run_all.sh --benchmark 1                 # enable cudnn.benchmark (off by default)
#   bash run_all.sh --skip-download --skip-train  # only evaluate -> summarize -> plot
#
# Note: batch defaults to 64. ultralytics uses nbs=64 to drive gradient accumulation:
#     batch=32 accumulates over 2 steps and batch=64 over 1 step. Both give an effective
#     batch size of 64, but batch=64 feeds more samples per forward pass.
# =============================================================================
set -euo pipefail

# ---------- arguments ----------
EPOCHS=150
BATCH=64
IMGSZ=640
DEVICE=0
WORKERS=8                       # DataLoader workers (AutoDL provides 10 vCPU)
CACHE=false                     # image cache: false / ram / disk
JOBS=8                          # parallel processes for VOC->YOLO preparation
BENCHMARK=0                     # 1 = enable cudnn.benchmark before training. It is off because the
                                # benchmarked convolution algorithms increased single-frame latency on
                                # the evaluation GPU (V100S, torch 2.0.0, AMP).
WITH_V5N=1                      # 1 = also run YOLOv5n as a lightweight detector baseline
REPEAT_SEEDS="1,2"              # extra seeds for the repeat runs; the plain run is seed 0
SKIP_DOWNLOAD=0
SKIP_PREPARE=0
SKIP_TRAIN=0
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # project root (self-contained, located from the script itself)
DATA_ROOT="${EXP_DIR}/data/datasets/VOC"                  # VOC source data under data/datasets/VOC
DATA_YOLO="${EXP_DIR}/data/yolo"                          # YOLO-format data
RUNS_DIR="${EXP_DIR}/output/runs"                         # training output (results live under output)

# Names of the three source tars (used to detect a manual upload)
TARS=("VOCtrainval_06-Nov-2007.tar" "VOCtest_06-Nov-2007.tar" "VOCtrainval_11-May-2012.tar")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --epochs)     EPOCHS="$2"; shift 2;;
    --batch)      BATCH="$2";  shift 2;;
    --imgsz)      IMGSZ="$2";  shift 2;;
    --device)     DEVICE="$2"; shift 2;;
    --workers)    WORKERS="$2"; shift 2;;
    --cache)      CACHE="$2";  shift 2;;
    --jobs)       JOBS="$2";   shift 2;;
    --benchmark)  BENCHMARK="$2"; shift 2;;
    --no-v5n)     WITH_V5N=0;  shift;;
    --repeat-seeds) REPEAT_SEEDS="$2"; shift 2;;
    --skip-download) SKIP_DOWNLOAD=1; shift;;
    --skip-prepare)  SKIP_PREPARE=1;  shift;;
    --skip-train)    SKIP_TRAIN=1;    shift;;
    *) echo "unknown option: $1"; exit 1;;
  esac
done

cd "$EXP_DIR"
mkdir -p output

log()  { echo ""; echo "########## $1 ##########"; }

# Readiness flags:
# raw_ready  = raw VOC is present and contains images (download and extraction both finished)
# tar_ready  = all three tars are in place (possibly uploaded manually, so only extraction is needed)
# yolo_ready = YOLO-format data was generated completely (preprocessing can be skipped)
raw_ready=0
# Raw data is complete only if all three checks pass: both years have enough JPEGImages, and
# the VOC2007 test subset is actually there. Counting files alone is not enough: VOC2007 trainval
# alone holds 5011 images and would pass a count check, while the 4952 images of VOC2007 test
# (the only source of the validation set, from VOCtest_06-Nov-2007.tar) would be missing unnoticed.
# Both 2007 tars extract into the same VOCdevkit/VOC2007, so merged JPEGImages should be 5011+4952=9963.
if [[ -d "$DATA_ROOT/VOCdevkit/VOC2007/JPEGImages" ]] && \
   [[ -d "$DATA_ROOT/VOCdevkit/VOC2012/JPEGImages" ]] && \
   [[ -s "$DATA_ROOT/VOCdevkit/VOC2007/ImageSets/Main/test.txt" ]] && \
   [[ $(ls -1 "$DATA_ROOT/VOCdevkit/VOC2007/JPEGImages" 2>/dev/null | wc -l) -gt 9000 ]] && \
   [[ $(ls -1 "$DATA_ROOT/VOCdevkit/VOC2012/JPEGImages" 2>/dev/null | wc -l) -gt 10000 ]]; then
  raw_ready=1
fi
# Tars may sit in $DATA_ROOT/.tar/ (the script's download directory) or in $DATA_ROOT/ (manual upload)
tar_ready=1
for t in "${TARS[@]}"; do
  if [[ ! -s "$DATA_ROOT/.tar/$t" ]] && [[ ! -s "$DATA_ROOT/$t" ]]; then tar_ready=0; fi
done
yolo_ready=0
# Three checks: enough images, labels matching images one-to-one, and empty label files below 1%.
# File counts alone do not validate the annotations: truncated objects must be kept, and an
# incorrect filter can produce many empty label files while the counts still match. Under the
# correct rule none of the three VOC subsets has an image whose objects are all difficult, so
# empty labels should be 0.
if [[ -s "$DATA_YOLO/train.txt" ]] && [[ -s "$DATA_YOLO/val.txt" ]] && \
   [[ -d "$DATA_YOLO/images/train" ]] && [[ -d "$DATA_YOLO/labels/train" ]]; then
  n_img=$(ls -1 "$DATA_YOLO/images/train" 2>/dev/null | wc -l)
  n_lbl=$(ls -1 "$DATA_YOLO/labels/train" 2>/dev/null | wc -l)
  n_empty=$(find "$DATA_YOLO/labels/train" -type f -empty 2>/dev/null | wc -l)
  if [[ "$n_img" -gt 1000 ]] && [[ "$n_lbl" -eq "$n_img" ]] && \
     [[ "$n_empty" -lt $(( n_img / 100 )) ]]; then
    yolo_ready=1
  else
    echo "[warning] existing YOLO data failed validation (images $n_img / labels $n_lbl / empty $n_empty); regenerating labels."
  fi
fi

log "[0/7] environment self-check"
# Environment fingerprint and version gate: this project is verified on Python 3.8.10 /
# PyTorch 2.0.0 / ultralytics 8.4.159. An AssertionError here means the script is running in a
# different environment; activate the project environment and try again.
python -c "import sys,torch,ultralytics; print('python',sys.executable,sys.version.split()[0],'| torch',torch.__version__,'| ultralytics',ultralytics.__version__,'| cuda',torch.cuda.is_available()); assert ultralytics.__version__=='8.4.159', 'ultralytics version mismatch (expected 8.4.159); run conda activate base first'; assert sys.version_info[:2]==(3,8), 'Python version mismatch (3.8.x required); run conda activate base first'"
python -c "import sys; sys.path.insert(0,'.'); from src.models.registry import ensure_registered; ensure_registered(); from ultralytics.nn import modules as nn; print('custom modules registered:', all(k in dir(nn) for k in ('LightAttention','C2fDW','CoordAtt','CBAM')))"
# GFLOPs dependency gate: the classic thop and ultralytics-thop share the same module name and
# path (site-packages/thop/), so they overwrite each other. With the classic package installed,
# get_flops raises and the error is swallowed by `except Exception: return 0.0`. Do not test
# `'ultralytics' in thop.__file__`: ultralytics-thop also lives at site-packages/thop/__init__.py
# with no "ultralytics" in the path, so that check would flag a correct install as broken. Only a
# behaviour check works: run get_flops once and confirm it is non-zero, which is exactly what
# evaluate.py relies on.
python -c "import sys; sys.path.insert(0,'.'); from src.models.registry import ensure_registered; ensure_registered(); from ultralytics import YOLO; from ultralytics.utils.torch_utils import get_flops; v=get_flops(YOLO('cfg/models/yolov8n_base.yaml').model, imgsz=640); assert v>0, 'GFLOPs is 0: thop missing or the classic package is installed. Fix: pip uninstall -y thop; pip install --no-deps --index-url https://pypi.org/simple/ ultralytics-thop==2.1.6'; print('GFLOPs dependency OK:', round(v,2))"

if [[ "$SKIP_DOWNLOAD" == "1" || "$raw_ready" == "1" ]]; then
  if [[ "$SKIP_DOWNLOAD" == "0" ]]; then
    log "[1/7] complete raw VOC data found at $DATA_ROOT, skipping download and extraction"
  else
    log "[1/7] --skip-download given, skipping"
  fi
elif [[ "$tar_ready" == "1" ]]; then
  log "[1/7] tars already present ($DATA_ROOT/.tar/ or $DATA_ROOT/), extracting without downloading"
  python scripts/download_data.py --root "$DATA_ROOT" --mirror auto
else
  log "[1/7] downloading VOC2007+2012 (pjreddie mirror by default, automatic official fallback, byte checksum + resumable; tars go to the .tar subdirectory)"
  python scripts/download_data.py --root "$DATA_ROOT" --mirror auto
fi

if [[ "$SKIP_PREPARE" == "1" ]]; then
  log "[2/7] --skip-prepare given, skipping"
elif [[ "$yolo_ready" == "1" ]]; then
  log "[2/7] complete YOLO data found at $DATA_YOLO, skipping preprocessing"
else
  log "[2/7] converting to YOLO format (train 16,551 / val 4,952, $JOBS parallel processes)"
  python scripts/prepare_voc.py --root "$DATA_ROOT" \
        --out "$DATA_YOLO" --skip-existing --jobs "$JOBS"
fi

V5N_OPTS=""
BENCH_OPTS=""
if [[ "$SKIP_TRAIN" == "0" ]]; then
  log "[3/7] training + evaluation (seven ablation/control configurations plus YOLOv5n)"
  if [[ "$WITH_V5N" == "1" ]]; then V5N_OPTS="--with-v5n"; fi
  if [[ "$BENCHMARK" == "1" ]]; then BENCH_OPTS="--benchmark"; fi
  # Re-pick the uniformly scaled YOLOv8n that matches LiteYOLO+'s compute budget and rewrite its
  # yaml (nothing is trained here, the candidates are only instantiated). run_exp.py trains that
  # yaml, so skipping this step would keep stale scale factors in the scaled baseline.
  python scripts/scan_scale.py --write cfg/models/yolov8n_scaled.yaml
  # Clear the ultralytics dataset cache: its hash is based on "total bytes of labels + images"
  # plus the path. Rebuilt labels change the byte total and should invalidate it automatically,
  # but deleting it explicitly removes any uncertainty introduced by version differences.
  rm -f "$DATA_YOLO"/labels/*.cache
  python scripts/run_exp.py --epochs "$EPOCHS" --batch "$BATCH" \
        --imgsz "$IMGSZ" --device "$DEVICE" \
        --workers "$WORKERS" --cache "$CACHE" $BENCH_OPTS $V5N_OPTS
  if [[ -n "$REPEAT_SEEDS" ]]; then
    log "[3b/7] repeat runs for seeds $REPEAT_SEEDS"
    python scripts/run_exp.py --epochs "$EPOCHS" --batch "$BATCH" \
          --imgsz "$IMGSZ" --device "$DEVICE" \
          --workers "$WORKERS" --cache "$CACHE" \
          --seeds "$REPEAT_SEEDS" $BENCH_OPTS $V5N_OPTS
  fi
else
  log "[3/7] skipping training, re-evaluating the existing best.pt only"
  python scripts/run_exp.py --skip-train --device "$DEVICE" $V5N_OPTS
fi

log "[4/7] seed aggregation -> output/seed_aggregate.{csv,json}"
python scripts/aggregate_seeds.py

log "[5/7] latency benchmark -> output/speed_bench.json"
python scripts/bench_speed.py --images 50 --rounds 3 --device "$DEVICE"

log "[6/7] operator profiling -> output/prof/*.json"
python scripts/profile_ops.py --frames 20 --device "$DEVICE"

log "[7/7] paper table, figures and architecture diagram"
python scripts/collect_results.py
python scripts/paper_table.py
python scripts/figures.py
python scripts/draw_arch.py --out output/figures

echo ""
echo "================ pipeline complete ================"
echo "  seed aggregate : $EXP_DIR/output/seed_aggregate.csv"
echo "  latency        : $EXP_DIR/output/speed_bench.json"
echo "  paper table    : $EXP_DIR/output/paper_table.csv"
echo "  figures        : $EXP_DIR/output/figures/"
echo "  curves         : $EXP_DIR/output/figures/train_curves/"