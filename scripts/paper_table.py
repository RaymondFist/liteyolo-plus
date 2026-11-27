# -*- coding: utf-8 -*-
"""
Build the paper-facing result table from two evidence files:
    output/seed_aggregate.csv   three-seed accuracy, parameter, computation and CI values
    output/speed_bench.json     randomized-order latency benchmark

Outputs:
    output/paper_table.csv
    output/paper_table.json

The table uses the three-seed mean for accuracy and the benchmark mean for latency.
The single-image timing reported by evaluate.py is kept as evaluate_ms and is not
used in the paper table.

Usage:
    python scripts/paper_table.py
"""
import argparse
import csv
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ORDER = [
    "yolov8n_base",
    "yolov8n_dwconv",
    "yolov8n_att",
    "yolov8n_ca",
    "yolov8n_cbam",
    "liteyolo_plus",
    "yolov8n_scaled",
    "yolov5n",
]


def read_seed_aggregate(path):
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["name"]] = row
    return rows


def read_speed(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {r["name"]: r for r in data["results"]}


def as_float(value):
    if value in (None, ""):
        return None
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--seed-agg", default=None)
    ap.add_argument("--speed", default=None)
    args = ap.parse_args()

    seed_path = args.seed_agg or os.path.join(args.out, "seed_aggregate.csv")
    speed_path = args.speed or os.path.join(args.out, "speed_bench.json")
    if not os.path.exists(seed_path):
        raise SystemExit(f"missing {seed_path}")
    if not os.path.exists(speed_path):
        raise SystemExit(f"missing {speed_path}")

    seed = read_seed_aggregate(seed_path)
    speed = read_speed(speed_path)

    rows = []
    for name in ORDER:
        if name not in seed:
            print(f"[skip] {name} missing from {seed_path}")
            continue
        s = seed[name]
        b = speed.get(name, {})
        rows.append({
            "name": name,
            "n": int(s["n"]),
            "mAP50": as_float(s["mAP50_mean"]),
            "mAP50_ci95": as_float(s["mAP50_ci95"]),
            "mAP50_95": as_float(s["mAP50_95_mean"]),
            "mAP50_95_ci95": as_float(s["mAP50_95_ci95"]),
            "params_M": as_float(s["params_M_mean"]),
            "gflops": as_float(s["gflops_mean"]),
            "latency_ms": as_float(b.get("mean_ms")),
            "fps": as_float(b.get("fps_mean")),
            "p50_ms": as_float(b.get("p50_ms")),
            "p90_ms": as_float(b.get("p90_ms")),
            "p99_ms": as_float(b.get("p99_ms")),
            "evaluate_ms": as_float(s["infer_ms_mean"]),
        })

    if not rows:
        raise SystemExit("no rows built")

    cols = list(rows[0].keys())
    csv_path = os.path.join(args.out, "paper_table.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(args.out, "paper_table.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    header = (f"{'model':<18}{'n':>3}{'mAP50':>8}{'±CI':>7}{'params':>8}"
              f"{'GFLOPs':>8}{'lat(ms)':>9}{'FPS':>7}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['name']:<18}{r['n']:>3}{r['mAP50']:>8.2f}{r['mAP50_ci95']:>7.2f}"
              f"{r['params_M']:>8.2f}{r['gflops']:>8.2f}{r['latency_ms']:>9.2f}{r['fps']:>7.1f}")
    print(f"\nWrote {csv_path}\n  and {json_path}")


if __name__ == "__main__":
    main()
