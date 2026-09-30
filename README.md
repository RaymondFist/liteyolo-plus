# liteyolo-plus: a lightweight object-detection experiment project

A lightweight YOLOv8 variant built for edge deployment.

- Baseline: `YOLOv8n`
- Main changes: a lightweight channel+spatial attention block (`LightAttention`) and a
  depthwise-separable C2f (`C2fDW`)
- Ablation chain: `yolov8n_base -> yolov8n_dwconv -> yolov8n_att -> liteyolo_plus`
- Attention controls: `yolov8n_ca` (Coordinate Attention) and `yolov8n_cbam` (CBAM), used as
  comparisons at the same accuracy level
- Dataset: VOC2007 + VOC2012 (object detection, 20 classes)

## 1. Environment (AutoDL cloud server)

Target deployment directory: `/root/autodl-tmp/mypro/liteyolo-plus/`

```bash
# An AutoDL PyTorch image (CUDA + PyTorch preinstalled) is recommended
bash setup_env.sh
```

The script installs the dependencies listed in `requirements.txt` and verifies that the GPU,
torch and custom-module registration are all usable.

## 2. Directory layout (self-contained, everything under the project root)

```
liteyolo-plus/                 # project root
├── data/                            # all experiment data (generated automatically, not committed)
│   ├── datasets/VOC/                #   raw VOC data (auto-downloaded or uploaded by hand)
│   │   ├── .tar/                    #       raw tar archives (download directory used by the scripts)
│   │   ├── *.tar                    #       you can also drop them here (manual upload; both places are recognised)
│   │   └── VOCdevkit/               #       extracted raw data
│   └── yolo/                        #   YOLO format (images/labels/train.txt/val.txt), generated automatically
├── src/                             # source code (training / evaluation / model definitions)
├── scripts/                         # pipeline scripts (download/prepare/scan_scale/run/collect/bench_speed/profile_ops/figures/draw_arch/smoke_report)
├── cfg/                             # configuration
│   ├── models/                      #   model yaml files
│   └── voc.yaml                     #   VOC data path configuration
├── output/                          # all experiment results (grouped into subdirectories)
│   ├── runs/                        #   training output (best.pt, results.csv; one subdirectory per model)
│   ├── figures/                     #   comparison charts and architecture diagrams
│   └── result_summary.{csv,json}    #   aggregated results
├── smoke_test.sh                    # smoke test (2x2 timing; run it before a full retrain)
└── run_all.sh                       # full pipeline in one command
```

All data, source, configuration and results live under the same project root, with no external
directory dependencies.

## 3. Full pipeline in one command (recommended)

```bash
bash run_all.sh --epochs 150 --batch 64 --device 0
```

The script runs the following steps in order (any of them can be skipped; see the comments in
the script):
0. Environment checks (Python / torch / ultralytics version gates plus custom-module registration)
1. Download VOC2007+2012 (pjreddie mirror by default, with automatic fallback to the official
   source, checksum verification and resume support)
2. Convert to YOLO format (`prepare_voc.py --skip-existing --jobs 8`)
3. Train and evaluate the ablation/control models (8 configurations; by default `--with-v5n`
   also adds a YOLOv5n comparison baseline; turn it off with `--no-v5n`)
4. Aggregate results (`collect_results.py` -> `output/result_summary.{csv,json}`)
5. Generate comparison charts and architecture diagrams (`figures.py`, `draw_arch.py` ->
   `output/figures/*.png`)

Existing data is detected automatically and skipped:
- If `$DATA_ROOT/VOCdevkit/VOC{2007,2012}/JPEGImages` already holds images, download and
  extraction are skipped.
- If all three tar archives are in place (uploaded by hand to either `$DATA_ROOT/.tar/` or
  `$DATA_ROOT/`), the download is skipped and only extraction runs.
- If `$DATA_YOLO/` (`data/yolo`) holds the expected number of images, every label file maps to
  an image, and fewer than 1% of the label files are empty, preprocessing is skipped.
  Comparing file counts alone is not enough to decide this: a bad label conversion seen earlier
  (truncated objects dropped by mistake) turned 31% of the labels into empty files while the
  counts still matched the image count exactly, so the contents have to be checked as well.

### Uploading the data by hand (optional, instead of auto-download)

To download the raw VOC data yourself and upload it, place the three tar archives in either of
these locations (the scripts check both):

```
liteyolo-plus/data/datasets/VOC/.tar/     <- directory used by the download script
liteyolo-plus/data/datasets/VOC/          <- manual uploads usually land here; also recognised
    VOCtrainval_06-Nov-2007.tar   460,032,000 B
    VOCtest_06-Nov-2007.tar       451,020,800 B
    VOCtrainval_11-May-2012.tar   1,999,639,040 B
```

`data/yolo/` is produced by the scripts (extract the tars and convert to YOLO format), so you do
not need to prepare it by hand. After uploading, just run `bash run_all.sh`: the script finds the
tars, skips the download, extracts them and continues with the rest of the pipeline.

Running the steps individually:

```bash
# (0) Download and prepare data (defaults to data/datasets/VOC and data/yolo inside the project; no paths needed)
python scripts/download_data.py
python scripts/prepare_voc.py

# (0b) Pick the uniformly scaled YOLOv8n that matches LiteYOLO+'s compute budget and write its
#      yaml. Nothing is trained here: the script instantiates the candidates on the grid and
#      prints parameter count, GFLOPs and C2f count next to the target, so it takes seconds.
python scripts/scan_scale.py --write cfg/models/yolov8n_scaled.yaml

# (1) The paper compares eight models trained under identical conditions: base -> dwconv -> att
#     -> ca -> cbam -> liteyolo_plus -> yolov5n -> scaled, where yolov8n_scaled is the uniform
#     scaling baseline at the same compute budget. All eight are trained and live in output/runs/.
#     Running run_exp.py without --only retrains the seven registered configurations
#     (add --with-v5n for YOLOv5n).
python scripts/run_exp.py --epochs 150 --batch 64 --device 0

# (1b, optional) Also train YOLOv5n as a lightweight detector baseline.
#      It is trained from scratch with the yolov5n.yaml shipped inside the ultralytics
#      package (no weights to download). Every model is trained from scratch without COCO
#      pretrained weights, which keeps the training conditions identical across models.
python scripts/run_exp.py --with-v5n --epochs 150 --batch 64 --device 0

# (1c) Dropped from the plan, deliberately absent here: the seed repeats, the two cross-factor
#      cells (C2fDW backbone with CBAM / Coordinate Attention) and the FP16 / INT8 exports.
#      Every model in the paper is reported from a single training run, so repeats are not
#      needed for the comparison the paper makes. The one run that is still useful is the
#      compute-matched baseline listed below.
python scripts/run_exp.py --only yolov8n_scaled --epochs 150 --batch 64 --device 0
#      scripts/run_remaining.sh full wraps this together with scan_scale.py and collect_results.py.
#      aggregate_seeds.py stays in the repository for a future revision that reports dispersion;
#      it is not part of the current results.

# (2) Aggregate results into output/result_summary.csv and output/result_summary.json
python scripts/collect_results.py

# (3) Generate comparison charts (bar charts / comparison plots / training curves) into output/figures/
python scripts/figures.py
python scripts/draw_arch.py --out output/figures

# (4) Latency and operator-level checks (replace the single-image timing of evaluate.py).
#     bench_speed.py times many images over several rounds and reshuffles the model order in
#     each round, so a drift of the GPU clock cannot masquerade as a model difference.
#     profile_ops.py attributes the GPU time to groups of operators and counts how many
#     convolution layers are depthwise / pointwise / standard.
python scripts/bench_speed.py --images 50 --rounds 3 --device 0
python scripts/profile_ops.py --frames 20 --device 0
python scripts/profile_ops.py --details liteyolo_plus

# (5) Lower-precision measurements (CUDA only). FP16 is measured in place; INT8 exports a
#     TensorRT engine by post-training quantisation on the validation split and caches it next
#     to best.pt (delete the .engine file to export again). Both write
#     output/<name>_{fp16,int8}.json, so the FP32 table stays untouched.
python src/evaluate.py --name liteyolo_plus \
    --weights output/runs/liteyolo_plus/weights/best.pt --half --device 0
python src/evaluate.py --name liteyolo_plus \
    --weights output/runs/liteyolo_plus/weights/best.pt --int8 --device 0
```

Single-model workflow (for debugging):
```bash
python src/train.py   --config cfg/models/yolov8n_base.yaml --epochs 150 --batch 64 --device 0
python src/evaluate.py --name yolov8n_att --weights output/runs/yolov8n_att/weights/best.pt --device 0
```

### Smoke test (run it before a full retrain)

```bash
bash smoke_test.sh                 # about 20 minutes
```

This runs a 2x2 timing matrix on the base model over `batch in {32,64} x cudnn.benchmark in
{0,1}`, measuring seconds per epoch, peak memory and GPU utilisation for each combination. The
full-retrain configuration is then picked from those numbers, so we don't spend a dozen hours on
settings that were never validated. The script also rebuilds the labels (repairing empty ones),
clears the old dataset cache, checks that the training protocol is applied as intended, and
writes `output/smoke/summary.txt`.

Once you are happy with the conclusion, clean up with:
`rm -rf output/runs/smoke_* output/smoke`

## 4. Output

- `output/runs/`: ultralytics training/validation output (per-epoch logs, best.pt, results.csv curves)
- `output/`: aggregated experiment data (`result_summary.{csv,json}`)
- `output/figures/`: comparison charts (mAP / parameter count / speed comparisons, per-model
  training curves, architecture diagrams)
- `cfg/models/`: model configs used for the ablations

## 5. Notes

- The dataset and weights are large, so `.gitignore` excludes `data/`, `output/runs/`,
  `output/smoke/`, `output/prof/` and `output/logs/` from version control.
- `evaluate.py` uses ultralytics' own `get_flops`/`get_num_params`, matching the official
  convention.
- The training protocol is set explicitly in `src/train.py` to SGD (momentum 0.937), learning
  rate 0.01, weight decay 0.0005, with linear warmup and cosine annealing. Do not go back to
  leaving it unspecified: ultralytics defaults to `optimizer='auto'`, which on this dataset
  selects MuSGD (lr=0.01, momentum=0.9), ignores lr0/momentum, and can leave different models on
  different optimizers.
- `cudnn.benchmark` is off by default (enable it with `--benchmark`). In practice it gave no
  speedup, and it pushed the single-frame inference time of the final independent validation from
  0.8/0.9 ms to 2.2/3.0 ms, so the convolution algorithms it picks are not trustworthy on this
  machine.