#!/usr/bin/env bash
# Remaining runs only: the measurement pass (no training) and the single compute-matched baseline.
#
# Everything else in the plan was dropped: the seed repeats (4 runs), the cross-factor cells
# (2 runs) and the FP16/INT8 export. With the seed analysis gone, yolov8n_scaled needs one run
# instead of three, so this script trains exactly one model.
#
#   bash scripts/run_remaining.sh          # measurement pass only          (about 30 minutes)
#   bash scripts/run_remaining.sh full     # measurement pass + scaled run  (about 7 hours)
#
# Run it on the GPU server, from the project root (the directory holding src/ and scripts/),
# with the base conda environment active: `conda activate base`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-measure}"
case "$MODE" in
  measure|full) ;;
  *) echo "usage: bash scripts/run_remaining.sh [measure|full]"; exit 1 ;;
esac

DATE="$(date +%Y%m%d)"
exec > >(tee -a "output/run_remaining_${DATE}.log") 2>&1

echo "=== mode: $MODE | root: $ROOT | $(date -Is) ==="
# Version gate, the same one run_all.sh and smoke_test.sh apply. The script used to print these
# versions without checking them, which is dangerous under nohup: an AutoDL image can carry
# several environments (e.g. comfyui), and the wrong one would run for hours before failing.
python - <<'PY'
import sys, torch, ultralytics
print("python   ", sys.version.split()[0])
print("torch    ", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("ultralyt ", ultralytics.__version__)
assert ultralytics.__version__ == "8.4.159", \
    "ultralytics version mismatch (expected 8.4.159); run conda activate base first"
assert sys.version_info[:2] == (3, 8), \
    "Python version mismatch (3.8.x required); run conda activate base first"
PY

echo
echo "=== [A1] which models have trained weights ==="
ls -1 output/runs/*/weights/best.pt 2>/dev/null || { echo "no weights found, stopping"; exit 1; }

echo
echo "=== [A1] operator breakdown of every trained model (no training) ==="
python scripts/profile_ops.py --frames 20 --device 0

echo
echo "=== [A1] top operators of liteyolo_plus (the paragraph in 4.6 quotes this) ==="
python scripts/profile_ops.py --names liteyolo_plus --details liteyolo_plus --top 15 --device 0

echo
echo "=== [A2] latency dispersion with randomised sweep order (no training) ==="
python scripts/bench_speed.py --images 50 --rounds 3 --device 0

if [ "$MODE" = "measure" ]; then
  echo
  echo "=== measurement pass done. Nothing was trained. ==="
  echo "Copy back: output/prof/ and output/speed_bench.json"
  exit 0
fi

echo
echo "=== [B1] scan the (width, depth) grid against the target compute budget ==="
python scripts/scan_scale.py --write cfg/models/yolov8n_scaled.yaml

echo
echo "=== check the printed gap: the scaled yaml must land within 1% of LiteYOLO+ GFLOPs ==="
echo "    if the scan warns, pass the candidate it prints via --write <that yaml> and re-run."
# The confirmation gate must work interactively, and it must not stall a nohup run. Reading the
# terminal from a background job raises SIGTTIN and stops the process, and reading /dev/null
# returns EOF, so under nohup the answer comes from the RUN_SCALED environment variable instead.
# `ps -o stat=` marks the foreground process group with '+', which is the reliable way to tell
# the two cases apart here: nohup does not redirect stdin, so `[ -t 0 ]` alone is not enough.
foreground=0
case "$(ps -o stat= -p $$ 2>/dev/null)" in *+*) foreground=1 ;; esac
if [ "$foreground" = 1 ] && [ -t 0 ]; then
  read -r -p "proceed with the scaled training run? [y/N] " ans
else
  ans="${RUN_SCALED:-}"
  echo "non-interactive shell: RUN_SCALED='${ans}'; set RUN_SCALED=1 to train the scaled model"
fi
case "$ans" in [yY1]*) ;; *) echo "stopped before training"; exit 0 ;; esac

echo
echo "=== [B2] train the compute-matched baseline (1 run, same conditions as the other models) ==="
python scripts/run_exp.py --only yolov8n_scaled --epochs 150 --batch 64 --device 0

echo
echo "=== [B3] aggregate every per-model json into the table used by 表 1 ==="
python scripts/collect_results.py
cat output/result_summary.csv

echo
echo "=== done. Copy back: output/*.json output/result_summary.csv output/prof/ output/speed_bench.json ==="
date -Is