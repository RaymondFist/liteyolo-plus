# -*- coding: utf-8 -*-
"""
Collect the seed-0 evaluation results from output/<name>.json and write:
    output/result_summary.csv    single-run metric summary (seed 0)
    output/result_summary.json

This file is a quick single-run view. The paper-facing table, which uses the three-seed
mean and the benchmark latency, is written by scripts/paper_table.py.

Usage:
    python scripts/collect_results.py
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Expected experiment order (ablation, attention baselines, reference models, then the
# compute-matched scaling baseline)
ORDER = ["yolov8n_base", "yolov8n_dwconv", "yolov8n_att", "yolov8n_ca", "yolov8n_cbam",
         "liteyolo_plus", "yolov8n_scaled", "yolov5n"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = OrderedDict()
    for name in ORDER:
        p = os.path.join(args.out, f"{name}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                rows[name] = json.load(f)
        else:
            print(f"[skip] {name}.json not found")

    if not rows:
        print("No evaluation results under output/; run run_exp.py or evaluate.py first.")
        return

    # Build the CSV
    csv_path = os.path.join(args.out, "result_summary.csv")
    cols = ["name", "mAP50", "mAP50_95", "params_M", "gflops", "infer_ms", "fps"]
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(cols) + "\n")
        for name, r in rows.items():
            f.write(",".join([name] + [str(r.get(c, "")) for c in cols[1:]]) + "\n")

    # Build the JSON
    json_path = os.path.join(args.out, "result_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(list(rows.values()), f, ensure_ascii=False, indent=2)

    # Print the table to the console
    hdr = f"{'model':<18}{'mAP50(%)':>10}{'params(M)':>10}{'GFLOPs':>9}{'infer(ms)':>10}{'FPS':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:<18}{r.get('mAP50',''):>10}{r.get('params_M',''):>10}"
              f"{r.get('gflops',''):>9}{r.get('infer_ms',''):>10}{r.get('fps',''):>8}")
    print(f"\nWrote {csv_path}\n  and {json_path}")


if __name__ == "__main__":
    main()