#!/usr/bin/env bash
# =============================================================================
# LiteYOLO+ smoke test: a 2x2 timing experiment before the full retrain
#   batch in {32, 64} x cudnn.benchmark in {0, 1}, N epochs each
#   Measures s/epoch, peak VRAM and GPU utilization so the full configuration is
#   chosen from a measured speedup, instead of spending another dozen hours on a
#   configuration that was never verified.
#
# Prerequisite: conda activate base (the script runs a version gate check)
#
# Usage:
#   bash smoke_test.sh                 # 5 epochs by default
#   bash smoke_test.sh --epochs 3      # faster, but only one steady-state sample
#   bash smoke_test.sh --jobs 10       # set VOC->YOLO preparation parallelism
#   bash smoke_test.sh --workers 6     # set DataLoader worker count
#   bash smoke_test.sh --model cfg/models/liteyolo_plus.yaml   # test a different model
#
# Output:
#   output/smoke/summary.txt          summary report (with the verdict)
#   output/smoke/<arm>.log            training log per arm
#   output/smoke/gpu_<arm>.csv        nvidia-smi samples (every 2 seconds)
#   output/runs/smoke_<arm>/          training output per arm (best.pt / results.csv)
# =============================================================================
set -euo pipefail

EPOCHS=5
JOBS=8
WORKERS=8
IMGSZ=640
DEVICE=0
CACHE=false
MODEL="cfg/models/yolov8n_base.yaml"

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${EXP_DIR}/data/datasets/VOC"
DATA_YOLO="${EXP_DIR}/data/yolo"
SMOKE_DIR="${EXP_DIR}/output/smoke"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --epochs)  EPOCHS="$2";  shift 2;;
    --jobs)    JOBS="$2";    shift 2;;
    --workers) WORKERS="$2"; shift 2;;
    --imgsz)   IMGSZ="$2";   shift 2;;
    --device)  DEVICE="$2";  shift 2;;
    --cache)   CACHE="$2";   shift 2;;
    --model)   MODEL="$2";   shift 2;;
    *) echo "unknown option: $1"; exit 1;;
  esac
done

cd "$EXP_DIR"
mkdir -p "$SMOKE_DIR"
log() { echo ""; echo "########## $1 ##########"; }

log "[0/5] environment gate + resource quota check"
python -c "import sys,torch,ultralytics;print('python',sys.executable,sys.version.split()[0],'| torch',torch.__version__,'| ultralytics',ultralytics.__version__,'| cuda',torch.cuda.is_available());assert ultralytics.__version__=='8.4.159','ultralytics version mismatch (expected 8.4.159); run conda activate base first';assert sys.version_info[:2]==(3,8),'Python version mismatch (3.8.x required); run conda activate base first'"
echo "  vCPU (nproc)      : $(nproc)"
echo "  cgroup cpu.max    : $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo 'not exposed (cgroup v1 environment)')"
echo "  cgroup cfs_quota  : $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo 'not exposed (cgroup v2 environment)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/  GPU               : /'

log "[1/5] rebuild labels in parallel (also fixes the 31% empty labels) + clear the old dataset cache"
# First confirm VOCdevkit is really complete: both 2007 tars extract into the same VOC2007
# directory, so image counts alone cannot tell whether only trainval was unpacked. The test
# subset must be present, since it is the only source of the validation set.
if [[ ! -s "$DATA_ROOT/VOCdevkit/VOC2007/ImageSets/Main/test.txt" ]] || \
   [[ ! -d "$DATA_ROOT/VOCdevkit/VOC2012/JPEGImages" ]]; then
  echo "  incomplete VOCdevkit (VOC2007 test or VOC2012 missing), extracting the existing tars first..."
  python scripts/download_data.py --root "$DATA_ROOT" --mirror auto
fi
echo "  empty-label images before rebuild: $(find "$DATA_YOLO/labels" -type f -empty 2>/dev/null | wc -l)"
t0=$SECONDS
python scripts/prepare_voc.py --root "$DATA_ROOT" --out "$DATA_YOLO" \
      --skip-existing --jobs "$JOBS"
echo "  preparation time            : $((SECONDS-t0))s"
n_empty=$(find "$DATA_YOLO/labels" -type f -empty 2>/dev/null | wc -l)
echo "  empty-label images after rebuild: $n_empty   (must be 0)"
if [[ "$n_empty" -ne 0 ]]; then
  echo "[fail] empty labels remain, so the filter rule did not take effect; aborting the smoke test."
  exit 1
fi
# The ultralytics dataset cache (labels/*.cache) is left over from the previous scan and must be
# deleted. Version 8.4.159 hashes "total bytes of labels + images" plus the path; rebuilt labels
# reset that byte total and should invalidate the cache automatically, but deleting it explicitly
# removes any uncertainty from version differences. Otherwise the old cache may be reused and the
# 31% empty labels may come back.
rm -f "$DATA_YOLO"/labels/*.cache
echo "  cleared labels/*.cache"
wc -l "$DATA_YOLO/train.txt" "$DATA_YOLO/val.txt" | sed 's/^/  sample index: /'

log "[2/5] 2x2 timing matrix (batch x cudnn.benchmark), $EPOCHS epochs per arm"
for B in 32 64; do
  for M in 0 1; do
    N="smoke_b${B}_m${M}"
    BO=""
    [[ "$M" == "1" ]] && BO="--benchmark"
    echo ""
    echo "---------- $N : batch=$B  cudnn.benchmark=$M ----------"
    ( while true; do
        nvidia-smi --query-gpu=utilization.gpu,memory.used \
                   --format=csv,noheader,nounits >> "$SMOKE_DIR/gpu_$N.csv" 2>/dev/null || true
        sleep 2
      done ) &
    SAMPLER=$!
    t0=$SECONDS
    python src/train.py --config "$MODEL" --epochs "$EPOCHS" --batch "$B" \
          --imgsz "$IMGSZ" --device "$DEVICE" --workers "$WORKERS" --cache "$CACHE" \
          $BO --name "$N" 2>&1 | tee "$SMOKE_DIR/$N.log"
    echo "[$N] wall-clock time $((SECONDS-t0))s"
    kill "$SAMPLER" 2>/dev/null || true
    wait "$SAMPLER" 2>/dev/null || true
  done
done

log "[3/5] verify the resolved configuration"
for N in smoke_b32_m0 smoke_b64_m1; do
  f="output/runs/$N/args.yaml"
  if [[ -f "$f" ]]; then
    echo "--- $f ---"
    grep -E '^(optimizer|lr0|momentum|weight_decay|cos_lr|warmup_epochs|close_mosaic|batch|imgsz|workers|cache|plots|amp|nbs):' "$f" || true
  else
    echo "[missing] $f"
  fi
done
echo ""
echo "  background image count (all arms should report 0 backgrounds):"
grep -hoE '[0-9]+ backgrounds' "$SMOKE_DIR"/*.log 2>/dev/null | sort | uniq -c || echo "    (no backgrounds line matched, so no annotation was empty)"
echo "  AMP passed checks (should be $EPOCHS per arm):"
grep -c 'AMP: checks passed' "$SMOKE_DIR"/*.log 2>/dev/null || true

log "[4/5] summary report -> output/smoke/summary.txt"
python scripts/smoke_report.py --base output --out "$SMOKE_DIR/summary.txt"

log "[5/5] next steps"
echo "  1) Run the full retrain with the configuration chosen in the verdict above (batch=64 with benchmark off by default)."
echo "  2) Once confirmed, clean up the smoke artifacts: rm -rf output/runs/smoke_* output/smoke"
echo "  3) Full retrain: bash run_all.sh --skip-download"
echo ""
echo "================ smoke test complete ================"