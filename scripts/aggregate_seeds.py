# -*- coding: utf-8 -*-
"""
Aggregate the seed-repeat runs into mean +- standard deviation and a paired comparison.

Every configuration in the paper was trained once, so a gap of a few tenths of a point cannot
be told apart from training noise. This script reads the per-run results written by
src/evaluate.py (output/<name>_s<seed>.json, produced by `scripts/run_exp.py --seeds 0,1,2`),
groups them by configuration and reports, per metric:

  - mean, sample standard deviation s (n-1 divisor) and the 95% confidence interval of the mean;
  - for one chosen metric, a paired t-test against a baseline configuration over the seeds the
    two have in common (all models are evaluated on the same 4952 validation images, so the
    runs are paired by seed), together with the mean difference and its 95% interval.

n is 3 by default, i.e. 2 degrees of freedom, which is very low power: a p-value above 0.05
does not mean the two configurations are equivalent, and a p-value below it does not turn a
point estimate into an ordering. Read the table mainly through the overlap of the +- std
intervals; the test is reported because it was asked for, not because n=3 can settle it.

A plain output/<name>.json counts as that configuration's seed-0 run, because src/train.py
defaults to --seed 0 and the runs trained before the repeats carry seed: 0 in their args.yaml;
the repeats only have to fill seeds 1 and 2 for those.

Writes output/seed_aggregate.csv and output/seed_aggregate.json.

Usage:
    python scripts/aggregate_seeds.py --baseline yolov8n_base
    python scripts/aggregate_seeds.py --names liteyolo_plus,yolov8n_base --metric mAP50_95
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    from scipy import stats
except ImportError:  # scipy is in requirements.txt; the base image may still lack it
    print("[error] this script needs scipy for the t distribution (pip install scipy)")
    sys.exit(1)

# Same order as scripts/collect_results.py, so the tables line up row by row.
ORDER = ["yolov8n_base", "yolov8n_dwconv", "yolov8n_att", "yolov8n_dwconv_cbam",
         "yolov8n_dwconv_ca", "yolov8n_ca", "yolov8n_cbam", "liteyolo_plus",
         "yolov8n_scaled", "yolov5n"]

RUN_RE = re.compile(r"^(.+)_s(\d+)\.json$")


def load_runs(out_dir, names=None):
    """Return {config: {seed: record}} for every result json under out_dir.

    `<name>_s<seed>.json` is read as seed <seed>. A plain `<name>.json` is read as the seed-0
    run: src/train.py defaults to --seed 0, and the models trained before the repeat runs all
    carry `seed: 0` and `deterministic: true` in their args.yaml, so they are seed-0 runs under
    the same conditions. An explicit <name>_s0.json wins over the plain file when both exist.
    Json files without the metric fields (result_summary.json, seed_aggregate.json, ...) are
    ignored.
    """
    runs = OrderedDict()
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".json"):
            continue
        stem = fn[:-5]
        m = RUN_RE.match(fn)
        name, seed = (m.group(1), int(m.group(2))) if m else (stem, 0)
        if names and name not in names:
            continue
        with open(os.path.join(out_dir, fn), encoding="utf-8") as f:
            rec = json.load(f)
        if not isinstance(rec, dict) or "mAP50" not in rec or "gflops" not in rec:
            continue
        if m is None and rec.get("name") not in (None, stem):
            continue
        runs.setdefault(name, {})[seed] = rec
    if names:
        # keep the requested order and drop configs that have no repeats yet
        runs = OrderedDict((n, runs[n]) for n in names if n in runs)
    return runs


def summarize(values):
    """mean, sample std, half-width of the 95% CI of the mean."""
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 and sd > 0 else 0.0
    return mean, sd, half


def paired(a, b, metric):
    """Paired t-test of a - b over the shared seeds; returns None if fewer than two."""
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    x = [a[s].get(metric) for s in shared]
    y = [b[s].get(metric) for s in shared]
    if any(v is None for v in x + y):
        return None
    diff = [xi - yi for xi, yi in zip(x, y)]
    t, p = stats.ttest_rel(x, y)
    dmean, dsd, dhalf = summarize(diff)
    return {"n": len(shared), "seeds": shared, "t": round(float(t), 3),
            "p": round(float(p), 4), "dof": len(shared) - 1,
            "diff_mean": round(dmean, 3), "diff_sd": round(dsd, 3),
            "diff_ci95": round(dhalf, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "output"))
    ap.add_argument("--baseline", default="yolov8n_base",
                    help="configuration every other one is compared against")
    ap.add_argument("--metric", default="mAP50",
                    help="metric used for the paired test (mAP50 / mAP50_95 / infer_ms / fps)")
    ap.add_argument("--names", default=None,
                    help="comma separated subset; defaults to the full set in ORDER")
    args = ap.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if not os.path.isdir(out_dir):
        print(f"[error] {out_dir} not found; run scripts/run_exp.py --seeds 0,1,2 first.")
        sys.exit(1)

    names = [n.strip() for n in args.names.split(",") if n.strip()] if args.names else None
    runs = load_runs(out_dir, names)
    if not runs:
        print(f"[error] no <name>_s<seed>.json under {out_dir}; "
              f"train with scripts/run_exp.py --seeds 0,1,2 first.")
        sys.exit(1)
    if not names:
        # configurations come out in the summary order first, then anything unexpected
        ordered = OrderedDict((n, runs[n]) for n in ORDER if n in runs)
        ordered.update((n, r) for n, r in runs.items() if n not in ordered)
        runs = ordered

    metrics = ["mAP50", "mAP50_95", "params_M", "gflops", "infer_ms", "fps"]
    baseline = runs.get(args.baseline)
    if baseline is None:
        print(f"[warn] baseline {args.baseline} has no seed runs; the paired test is skipped")

    rows = []
    for name, by_seed in runs.items():
        seeds = sorted(by_seed)
        rec = {"name": name, "seeds": seeds, "n": len(seeds), "metrics": {}}
        for m in metrics:
            values = [by_seed[s][m] for s in seeds if m in by_seed[s]]
            if not values:
                continue
            mean, sd, half = summarize(values)
            rec["metrics"][m] = {"mean": round(mean, 3), "std": round(sd, 3),
                                 "ci95": round(half, 3),
                                 "values": [round(v, 3) for v in values]}
        if baseline is not None and name != args.baseline:
            rec["vs_baseline"] = paired(by_seed, baseline, args.metric)
        rows.append(rec)

    csv_path = os.path.join(out_dir, "seed_aggregate.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        cols = ["name", "n"]
        for m in metrics:
            cols += [f"{m}_mean", f"{m}_std", f"{m}_ci95"]
        cols += [f"d_{args.metric}", f"d_{args.metric}_ci95", "p_value", "dof"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            line = [r["name"], str(r["n"])]
            for m in metrics:
                v = r["metrics"].get(m)
                line += [str(v["mean"]), str(v["std"]), str(v["ci95"])] if v else ["", "", ""]
            pb = r.get("vs_baseline")
            line += [str(pb["diff_mean"]), str(pb["diff_ci95"]), str(pb["p"]), str(pb["dof"])] \
                if pb else ["", "", "", ""]
            f.write(",".join(line) + "\n")

    payload = {
        "baseline": args.baseline,
        "paired_metric": args.metric,
        "note": "n is the number of seeds; with n=3 the paired t-test has 2 degrees of freedom "
                "and very low power, so a non-significant p-value must not be read as "
                "equivalence, nor a significant one as a ranking of the modules. A plain "
                "<name>.json is counted as the seed-0 run (train.py default seed).",
        "runs": rows,
    }
    json_path = os.path.join(out_dir, "seed_aggregate.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    hdr = f"{'config':<24}{'n':>3}{'mAP50':>20}{'mAP50_95':>20}{'infer(ms)':>20}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        def cell(m):
            v = r["metrics"].get(m)
            return f"{v['mean']:.2f} +- {v['ci95']:.2f}" if v else "-"
        print(f"{r['name']:<24}{r['n']:>3}{cell('mAP50'):>20}{cell('mAP50_95'):>20}"
              f"{cell('infer_ms'):>20}")

    if baseline is not None:
        print(f"\npaired {args.metric} against {args.baseline} (same seeds, same val split):")
        for r in rows:
            if r["name"] == args.baseline:
                continue
            pb = r.get("vs_baseline")
            if pb is None:
                print(f"  {r['name']:<24} n<2 shared seeds, not tested")
            else:
                print(f"  {r['name']:<24} d={pb['diff_mean']:+.3f} "
                      f"[{pb['diff_mean'] - pb['diff_ci95']:+.3f}, "
                      f"{pb['diff_mean'] + pb['diff_ci95']:+.3f}]  "
                      f"t={pb['t']:+.3f}  p={pb['p']:.4f}  dof={pb['dof']}")

    short = [r["name"] for r in rows if r["n"] < 3]
    if short:
        print(f"\n[warn] fewer than 3 seeds for {', '.join(short)}; "
              f"the intervals there are not comparable across rows.")
    print("\n[warn] n=3 gives 2 degrees of freedom. Use the interval overlap as the main "
          "reading; do not report p<0.05 as proof that one module is better than another.")

    print(f"\nWrote {csv_path}\n  and {json_path}")


if __name__ == "__main__":
    main()