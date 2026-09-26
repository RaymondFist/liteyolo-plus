#!/usr/bin/env bash
# Install the LiteYOLO+ experiment environment on an AutoDL cloud server
set -e

echo "=== [1/5] Check GPU and CUDA ==="
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available())"

echo "=== [2/5] Install pip dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt

echo "=== [3/5] Verify ultralytics ==="
python -c "import ultralytics; print('ultralytics', ultralytics.__version__)"

echo "=== [4/5] Self-check custom module registration ==="
python -c "import sys; sys.path.insert(0, '.'); from src.models.registry import ensure_registered; ensure_registered(); from ultralytics.nn import modules as nn; print('custom modules registered:', all(k in dir(nn) for k in ('LightAttention','C2fDW','CoordAtt','CBAM')))"

echo "=== [5/5] Confirm the GFLOPs dependency (must be ultralytics-thop) ==="
# The classic thop and ultralytics-thop share the same module name and install into
# site-packages/thop/, so they overwrite each other. With the classic package its profile()
# is incompatible with ultralytics: get_flops raises and the error is silently swallowed by
# `except Exception: return 0.0`, which shows up as GFLOPs being 0.0 everywhere. A module-path
# check does not help: ultralytics-thop's path also lacks 'ultralytics'. Only a behaviour check
# works.
python -c "import sys; sys.path.insert(0,'.'); from src.models.registry import ensure_registered; ensure_registered(); from ultralytics import YOLO; from ultralytics.utils.torch_utils import get_flops; v=get_flops(YOLO('cfg/models/yolov8n_base.yaml').model, imgsz=640); assert v>0, 'GFLOPs is 0: thop missing or the classic package is installed. Fix: pip uninstall -y thop; pip install --no-deps --index-url https://pypi.org/simple/ ultralytics-thop==2.1.6'; print('ultralytics-thop OK, GFLOPs =', round(v,2))"

echo "Environment ready."