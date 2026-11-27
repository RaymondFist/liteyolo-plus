# liteyolo-plus: a controlled evaluation of lightweight modules on YOLOv8n

This project evaluates two lightweight modifications on YOLOv8n under one training and
evaluation protocol:

- **C2fDW**: a depthwise-separable C2f block that replaces the four identity-channel C2f
  blocks in the backbone.
- **LightAttention**: a lightweight channel-spatial attention block inserted on the three
  neck branches that feed the detection heads (P3, P4 and P5).
- **LiteYOLO+**: the combined configuration.

The study measures accuracy, parameter count, computation, latency and operator composition.
It does not claim an accuracy or latency advantage over a uniformly scaled YOLOv8n. The
experiments use a server GPU (Tesla V100S, FP32). Embedded deployment, quantisation and
hardware power are outside the scope.

## Configurations

| Name | Description |
|---|---|
| `yolov8n_base` | YOLOv8n baseline |
| `yolov8n_dwconv` | C2fDW in the backbone |
| `yolov8n_att` | LightAttention on P3, P4 and P5 |
| `yolov8n_ca` | Coordinate Attention control at the same positions |
| `yolov8n_cbam` | CBAM control at the same positions |
| `liteyolo_plus` | C2fDW and LightAttention combined |
| `yolov8n_scaled` | Uniformly scaled YOLOv8n at the same compute budget |
| `yolov5n` | YOLOv5n reference detector |

The eight configurations use the same dataset, training schedule and evaluation pipeline.
The two attention controls use the same insertion points, the same number of modules and the
same training configuration as LightAttention.

## Protocol

**Dataset.** PASCAL VOC 2007 and 2012, 20 classes; 16,551 training images and 4,952
validation images.

**Training.** 150 epochs, batch 64, input 640, SGD with learning rate 0.01, momentum 0.937,
weight decay 0.0005, 3 warmup epochs, cosine schedule, mosaic disabled for the last 10
epochs, no COCO pretrained weights. Seeds 0, 1 and 2.

**Accuracy.** Mean and 95% confidence interval over the three seeds. Paired comparisons use
the seed-matched runs and report the mean difference, its interval and a paired t-test.

**Latency.** 50 images per round, 3 measured rounds after one warmup round, randomized model
order in each round, batch 1, FP32, end-to-end `predict` with the default IoU and maximum
detection settings. The benchmark reports the mean, standard deviation, minimum, maximum and
the 50th, 90th and 99th percentiles, plus a bare-forward time without post-processing.

**Operator composition.** `profile_ops.py` counts depthwise, pointwise and standard
convolutions and groups the GPU time by operator.

## Evidence files

| File | Content |
|---|---|
| `output/seed_aggregate.csv` / `.json` | Per-seed results, mean, standard deviation, 95% confidence interval, paired difference and p-value |
| `output/speed_bench.json` | Randomized-order latency benchmark |
| `output/prof/*.json` | Operator counts and operator-level timing |
| `output/paper_table.csv` / `.json` | Paper-facing table: three-seed accuracy, parameters, computation and benchmark latency |
| `output/result_summary.csv` / `.json` | Seed-0 single-run summary with single-image timing; not the paper table |
| `output/figures/` | Comparison figures and architecture diagrams |
| `output/runs/<name>/` | Training logs, `args.yaml`, `results.csv` and weights for the seed-0 run |
| `output/runs/<name>_s1`, `_s2` | Repeat runs for seeds 1 and 2 |

`paper_table.py` combines `seed_aggregate.csv` (accuracy, parameters, computation) with
`speed_bench.json` (latency). `figures.py` reads `paper_table.json` by default. The
single-image timing in `evaluate.py` and `result_summary.csv` is a quick check and is not
used in the paper table.

## Environment

Verified with Python 3.8.10, PyTorch 2.0.0, ultralytics 8.4.159 and CUDA 11.8. The project is
self-contained; all paths are resolved from the project root.

```bash
bash setup_env.sh
```

## Full pipeline

```bash
bash run_all.sh --epochs 150 --batch 64 --device 0
```

The script runs the following steps:

0. Environment and version checks, including custom-module registration and a GFLOPs check.
1. Download VOC2007 and VOC2012 (mirror with official fallback, checksum verification and
   resume support).
2. Convert the annotations to YOLO format (`prepare_voc.py --skip-existing --jobs 8`).
3. Train and evaluate the seed-0 runs, then the repeat runs for seeds 1 and 2.
4. Aggregate the seeds (`aggregate_seeds.py`).
5. Run the latency benchmark (`bench_speed.py --images 50 --rounds 3`).
6. Run operator profiling (`profile_ops.py --frames 20`).
7. Build `paper_table.csv` / `.json`, the figures and the architecture diagrams.

Useful options:

```bash
bash run_all.sh --repeat-seeds ""          # seed 0 only
bash run_all.sh --no-v5n                   # seven configurations, without YOLOv5n
bash run_all.sh --skip-download --skip-prepare
bash run_all.sh --skip-train               # evaluate existing weights and rebuild the tables
bash run_all.sh --benchmark 1              # enable cudnn.benchmark
```

The repeat runs add two training runs per configuration. With eight configurations, the full
protocol trains 24 models.

## Individual steps

```bash
# Data
python scripts/download_data.py
python scripts/prepare_voc.py --skip-existing --jobs 8

# Compute-matched baseline definition
python scripts/scan_scale.py --write cfg/models/yolov8n_scaled.yaml

# Seed 0, then repeats
python scripts/run_exp.py --epochs 150 --batch 64 --device 0
python scripts/run_exp.py --epochs 150 --batch 64 --device 0 --seeds 1,2

# Aggregation and measurement
python scripts/aggregate_seeds.py
python scripts/bench_speed.py --images 50 --rounds 3 --device 0
python scripts/profile_ops.py --frames 20 --device 0

# Paper table and figures
python scripts/collect_results.py          # seed-0 summary
python scripts/paper_table.py              # paper-facing table
python scripts/figures.py
python scripts/draw_arch.py --out output/figures
```

Single-model workflow:

```bash
python src/train.py --config cfg/models/yolov8n_base.yaml --epochs 150 --batch 64 --device 0
python src/evaluate.py --name yolov8n_att \
    --weights output/runs/yolov8n_att/weights/best.pt --device 0
```

## Data layout

```
liteyolo-plus/
├── data/
│   ├── datasets/VOC/
│   │   ├── .tar/                    download directory
│   │   ├── *.tar                    manually uploaded archives are also recognised
│   │   └── VOCdevkit/               extracted VOC data
│   └── yolo/                        YOLO-format images, labels, train.txt and val.txt
├── src/                             training, evaluation and model definitions
├── scripts/                         data preparation, training, aggregation, measurement, figures
├── cfg/models/                      model YAML files
├── cfg/voc.yaml                     dataset paths
└── output/                          runs, aggregate files, tables, figures and profiles
```

The three source archives are:

```
VOCtrainval_06-Nov-2007.tar    460,032,000 B
VOCtest_06-Nov-2007.tar        451,020,800 B
VOCtrainval_11-May-2012.tar  1,999,639,040 B
```

`data/yolo/` is generated by the preparation script. The script validates the number of
images, the one-to-one match between images and labels, and the share of empty label files
before it skips preparation.

## Output

- `output/seed_aggregate.csv` / `.json`: three-seed statistics.
- `output/speed_bench.json`: latency benchmark.
- `output/paper_table.csv` / `.json`: paper-facing table.
- `output/figures/`: mAP comparison, mAP difference, parameter and computation comparison,
  latency comparison, architecture diagrams and per-model training curves.
- `output/runs/`: training output for each run.

## Reproduction notes

- The paper reports three seeds. The canonical run is seed 0 and uses the plain model names;
  the repeats use `_s1` and `_s2`. `aggregate_seeds.py` treats a plain `<name>.json` as seed 0.
- `result_summary.csv` is a seed-0 single-run view. It is not the source of the paper table.
- `paper_table.csv` is the source for the paper's accuracy, parameter, computation and latency
  values. The accuracy columns come from `seed_aggregate.csv`; the latency columns come from
  `speed_bench.json`.
- `evaluate.py` reports single-image timing. The paper uses the randomized benchmark in
  `bench_speed.py`.
- The training protocol is set explicitly in `src/train.py`: SGD, learning rate 0.01, momentum
  0.937, weight decay 0.0005, 3 warmup epochs, cosine schedule, 150 epochs, batch 64 and input
  640. The optimizer is not left to the ultralytics `auto` setting.
- `cudnn.benchmark` is off by default. Enabling it increased single-frame latency on the
  evaluation GPU.
- The dataset and the weights are large. `.gitignore` excludes `data/`, `output/runs/`,
  `output/smoke/` and `output/logs/`. `output/prof/*.json` is kept because it supports the
  operator-count result.

## Smoke test

```bash
bash smoke_test.sh
```

The script runs a 2x2 timing matrix on the baseline model over batch sizes 32 and 64 and
`cudnn.benchmark` values 0 and 1. It records seconds per epoch, peak memory and GPU
utilisation, rebuilds the labels, clears the dataset cache and writes
`output/smoke/summary.txt`. Remove `output/smoke/` after the check.
