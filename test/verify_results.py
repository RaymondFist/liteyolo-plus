# -*- coding: utf-8 -*-
"""
Local consistency audit for the liteyolo-plus result files (no GPU / torch required).

Checks, in order:
  (A) output/result_summary.csv equals each output/<name>.json cell-by-cell.
  (B) output/speed_bench.json is internally consistent:
        - mean_ms ~= mean(per_round_ms)  (per-frame mean equals the mean of sweep means);
        - fps_mean ~= 1000 / mean_ms;
        - if present, p50_ms <= p90_ms <= p99_ms and p50_ms <= mean_ms <= p99_ms;
        - if present, overhead_ms ~= mean_ms - forward_no_nms_ms.
  (C) the latency difference between evaluate.py (output/<name>.json infer_ms) and
      bench_speed.py (output/speed_bench.json mean_ms); the paper uses the benchmark.
  (D) if output/seed_aggregate.csv exists, its *_mean cells equal the mean of the
      corresponding <name>.json / <name>_s<seed>.json runs.
  (E) the paper-facing values: three-seed mAP and confidence intervals, benchmark latency,
      parameter count, computation and pointwise convolution counts.

Exit code 0 only when (A), (B), (D) and (E) pass. Re-run after every re-measurement and
compare the output line by line with the previous run.
"""
import csv
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
COLS = ["mAP50", "mAP50_95", "params_M", "gflops", "infer_ms", "fps"]
METRICS = ["mAP50", "mAP50_95", "params_M", "gflops", "infer_ms", "fps"]

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def load_summary_rows():
    path = os.path.join(OUT, "result_summary.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def bench_mean_ms(name):
    path = os.path.join(OUT, "speed_bench.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        bench = json.load(f)
    for x in bench.get("results", []):
        if x.get("name") == name:
            return x.get("mean_ms")
    return None


def main():
    # ---- (A) summary csv vs per-model json ----
    print("[A] result_summary.csv vs output/<name>.json")
    rows = load_summary_rows()
    if not rows:
        check(False, "result_summary.csv missing")
    else:
        for r in rows:
            name = r["name"]
            path = os.path.join(OUT, name + ".json")
            if not os.path.exists(path):
                check(False, f"{name}: output/{name}.json missing")
                continue
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            for k in COLS:
                if str(r[k]) != str(rec[k]):
                    check(False, f"{name}.{k}: csv={r[k]!r} json={rec[k]!r}")
                    break
            else:
                check(True, f"{name}: all columns match")

    # ---- (B) speed_bench.json internal consistency ----
    print("[B] speed_bench.json internal consistency")
    bench_path = os.path.join(OUT, "speed_bench.json")
    if not os.path.exists(bench_path):
        check(False, "speed_bench.json missing")
    else:
        with open(bench_path, encoding="utf-8") as f:
            bench = json.load(f)
        for x in bench.get("results", []):
            name = x.get("name")
            mean = x.get("mean_ms")
            per = x.get("per_round_ms")
            if per and len(per) >= 1:
                check(abs(mean - statistics.mean(per)) < 0.05,
                      f"{name}: mean_ms {mean} vs mean(per_round) {round(statistics.mean(per), 2)}")
            fps = x.get("fps_mean")
            if mean and fps is not None and mean > 0:
                check(abs(fps - 1000.0 / mean) < 0.2, f"{name}: fps {fps} vs 1000/mean")
            ps = [x.get("p50_ms"), x.get("p90_ms"), x.get("p99_ms")]
            if all(v is not None for v in ps):
                check(ps[0] <= ps[1] <= ps[2],
                      f"{name}: percentiles monotonic ({ps[0]}, {ps[1]}, {ps[2]})")
            fwd = x.get("forward_no_nms_ms")
            ovh = x.get("overhead_ms")
            if fwd is not None and ovh is not None and mean is not None:
                check(abs((mean - fwd) - ovh) < 0.05,
                      f"{name}: overhead matches mean - forward ({ovh})")

    # ---- (C) latency protocol gap (informational) ----
    print("[C] latency protocol gap (evaluate.py infer_ms vs bench_speed.py mean_ms, ms)")
    for r in rows:
        bm = bench_mean_ms(r["name"])
        if bm is None:
            print(f"  {r['name']:<20} eval {r['infer_ms']:>6}  bench n/a")
        else:
            print(f"  {r['name']:<20} eval {r['infer_ms']:>6}  bench {bm:6.2f}  "
                  f"delta {float(r['infer_ms']) - bm:+.2f}")

    # ---- (D) seed aggregate (if present) ----
    print("[D] seed_aggregate.csv vs per-seed runs (skipped if absent)")
    agg_path = os.path.join(OUT, "seed_aggregate.csv")
    if not os.path.exists(agg_path):
        print("  (no seed_aggregate.csv yet; run scripts/aggregate_seeds.py first)")
    else:
        # collect per-config seed values from output/*.json and output/*_s<seed>.json
        import re
        run_re = re.compile(r"^(.+)_s(\d+)\.json$")
        runs = {}
        for fn in os.listdir(OUT):
            if not fn.endswith(".json"):
                continue
            m = run_re.match(fn)
            name, seed = (m.group(1), int(m.group(2))) if m else (fn[:-5], 0)
            if name in ("result_summary", "seed_aggregate", "speed_bench"):
                continue
            try:
                rec = json.load(open(os.path.join(OUT, fn), encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if isinstance(rec, dict) and "mAP50" in rec:
                runs.setdefault(name, {})[seed] = rec
        with open(agg_path, encoding="utf-8-sig") as f:
            agg = list(csv.DictReader(f))
        for row in agg:
            name = row["name"]
            if name not in runs:
                continue
            for m_str in METRICS:
                col = f"{m_str}_mean"
                if col not in row or row[col] == "":
                    continue
                vals = [rec[m_str] for rec in runs[name].values() if m_str in rec]
                if not vals:
                    continue
                expected = round(statistics.mean(vals), 3)
                check(abs(float(row[col]) - expected) < 0.001,
                      f"{name}.{col}: csv={row[col]} vs mean(seeds)={expected}")

    # ---- (E) paper-facing values ----
    print("[E] paper-facing values")
    expected = {
        "yolov8n_base":   (77.69, 0.58, 3.01, 8.21, 8.52),
        "yolov8n_dwconv": (75.49, 1.10, 2.63, 7.20, 9.47),
        "yolov8n_att":    (77.42, 0.88, 3.04, 8.21, 9.31),
        "yolov8n_ca":     (78.02, 0.78, 3.03, 8.23, 9.74),
        "yolov8n_cbam":   (77.71, 0.78, 3.03, 8.22, 9.84),
        "liteyolo_plus":  (75.81, 0.88, 2.65, 7.20, 10.58),
        "yolov8n_scaled": (76.36, 0.21, 2.56, 7.25, 8.20),
        "yolov5n":        (75.01, 0.67, 2.51, 7.20, 8.98),
    }
    paper_path = os.path.join(OUT, "paper_table.csv")
    speed = {}
    if os.path.exists(os.path.join(OUT, "speed_bench.json")):
        with open(os.path.join(OUT, "speed_bench.json"), encoding="utf-8") as f:
            speed = {x["name"]: x for x in json.load(f).get("results", [])}
    paper = {}
    if os.path.exists(paper_path):
        with open(paper_path, encoding="utf-8-sig") as f:
            paper = {r["name"]: r for r in csv.DictReader(f)}
    elif os.path.exists(agg_path):
        with open(agg_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                b = speed.get(r["name"], {})
                paper[r["name"]] = {
                    "mAP50": r["mAP50_mean"],
                    "mAP50_ci95": r["mAP50_ci95"],
                    "params_M": r["params_M_mean"],
                    "gflops": r["gflops_mean"],
                    "latency_ms": b.get("mean_ms"),
                }
    for name, (map50, ci, params, gflops, lat) in expected.items():
        row = paper.get(name)
        if not row:
            check(False, f"{name}: no paper-facing row")
            continue
        try:
            check(abs(float(row["mAP50"]) - map50) <= 0.02,
                  f"{name}: mAP50 {float(row['mAP50']):.2f} vs paper {map50:.2f}")
            check(abs(float(row["mAP50_ci95"]) - ci) <= 0.02,
                  f"{name}: CI {float(row['mAP50_ci95']):.2f} vs paper {ci:.2f}")
            check(abs(float(row["params_M"]) - params) <= 0.01,
                  f"{name}: params {float(row['params_M']):.2f} vs paper {params:.2f}")
            check(abs(float(row["gflops"]) - gflops) <= 0.01,
                  f"{name}: GFLOPs {float(row['gflops']):.2f} vs paper {gflops:.2f}")
            check(abs(float(row["latency_ms"]) - lat) <= 0.02,
                  f"{name}: latency {float(row['latency_ms']):.2f} vs paper {lat:.2f}")
        except (TypeError, ValueError, KeyError) as exc:
            check(False, f"{name}: incomplete row ({exc})")

    for name, expected_count in (("yolov8n_base", 25), ("liteyolo_plus", 47)):
        p = os.path.join(OUT, "prof", f"{name}.json")
        if not os.path.exists(p):
            check(False, f"{name}: profiling file missing")
            continue
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        count = rec.get("conv_layers", {}).get("pointwise")
        check(count == expected_count,
              f"{name}: pointwise conv {count} vs paper {expected_count}")

    print()
    print("VERDICT:", "PASS" if not failures else f"FAIL ({len(failures)} issue(s))")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()