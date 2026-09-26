# -*- coding: utf-8 -*-
"""Smoke-test summary report: the 2x2 timing matrix of batch x cudnn.benchmark.

Usage:
    python scripts/smoke_report.py                          # read output/ by default
    python scripts/smoke_report.py --out output/smoke/summary.txt
    python scripts/smoke_report.py --base /tmp/offline       # offline rerun (<base>/runs + <base>/smoke)

Inputs:
    <base>/runs/<arm>/results.csv    ultralytics training log (time column is cumulative seconds)
    <base>/smoke/gpu_<arm>.csv       nvidia-smi samples (utilization.gpu, memory.used)

Two easy mistakes:
  1) the time column has no fixed position in results.csv (observed in column 2, not the
     last one), so it must be looked up by name;
  2) time is cumulative, so only the difference between neighbouring rows is the duration
     of one epoch. Row 1 already carries the one-off cost before training (dataset scan,
     AMP check, cuDNN searching for the first algorithm), which means the first difference
     really describes epoch 2; one more entry is skipped by default as a warm-up buffer, so
     the steady-state mean starts at epoch 3.
"""
import argparse
import csv
import os
import re
import statistics
import sys

ARMS = ["smoke_b32_m0", "smoke_b32_m1", "smoke_b64_m0", "smoke_b64_m1"]
TRAIN_IMGS = 16551          # VOC2012 trainval 11540 + VOC2007 trainval 5011
N_MODELS, N_EPOCHS = 7, 150  # full retrain scale (6 ablation/baseline runs + YOLOv5n)


def read_epoch_seconds(csv_path, skip):
    """Return (steady-state seconds per epoch, all seconds per epoch); the time column is
    located by name.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r and any(x.strip() for x in r)]
    if len(rows) < 2:
        raise ValueError(f"{csv_path} has too few rows")
    hdr = [h.strip() for h in rows[0]]
    if "time" not in hdr:
        raise ValueError(f"{csv_path} has no time column; columns found: {hdr}")
    ti = hdr.index("time")
    t = [float(r[ti]) for r in rows[1:]]
    diffs = [round(t[i] - t[i - 1], 2) for i in range(1, len(t))]
    diffs = [d for d in diffs if d > 0]                 # drop occasional jumps in the cumulative column
    use = diffs[skip:] if len(diffs) > skip + 1 else diffs
    return use, diffs


def read_gpu(gpu_csv):
    """Return (GPU utilization list, memory MB list); empty lists when the file is missing."""
    utils, mems = [], []
    if not os.path.exists(gpu_csv):
        return utils, mems
    with open(gpu_csv, encoding="utf-8") as f:
        for line in f:
            p = [x for x in re.split(r"[,\s]+", line.strip()) if x]
            if len(p) < 2:
                continue
            try:
                utils.append(float(p[0]))
                mems.append(float(p[1]))
            except ValueError:
                continue
    return utils, mems


def parse_arm(name):
    m = re.match(r"smoke_b(\d+)_m(\d)", name)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="output", help="output root containing runs/ and smoke/")
    ap.add_argument("--names", default=",".join(ARMS), help="experiment names to summarize (comma-separated)")
    ap.add_argument("--skip", type=int, default=1,
                    help="skip the first N per-epoch durations. The first one corresponds to "
                         "epoch 2 (the one-off cost of epoch 1 is already inside the cumulative "
                         "start), and one more is skipped by default as a warm-up buffer, so the "
                         "mean starts at epoch 3")
    ap.add_argument("--out", default=None, help="also write the report to this file")
    args = ap.parse_args()

    arms = [a.strip() for a in args.names.split(",") if a.strip()]
    naive = set()
    for a in arms:
        b, m = parse_arm(a)
        if b in (32, 64) and m in (0, 1):
            naive.add((b, m))

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit("=" * 78)
    emit("Smoke test summary: 2x2 timing matrix of batch x cudnn.benchmark")
    emit(f"data root: {os.path.abspath(args.base)}   steady state: skips the first {args.skip} epoch(s)")
    emit("=" * 78)

    res = {}
    for a in arms:
        csvp = os.path.join(args.base, "runs", a, "results.csv")
        if not os.path.exists(csvp):
            emit(f"[missing] {csvp}")
            continue
        try:
            use, diffs = read_epoch_seconds(csvp, args.skip)
        except ValueError as e:
            emit(f"[skip] {e}")
            continue
        s = sum(use) / len(use)
        u, mem = read_gpu(os.path.join(args.base, "smoke", f"gpu_{a}.csv"))
        b, m = parse_arm(a)
        res[a] = dict(batch=b, bench=m, s=s, use=use, diffs=diffs,
                      util=statistics.mean(u) if u else None,
                      util_max=max(u) if u else None,
                      mem=max(mem) if mem else None, n_gpu=len(u))

    if not res:
        emit("\nNo usable smoke results. Run bash smoke_test.sh on the GPU box first.")
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        return 1

    emit("")
    emit(f"{'arm':<16}{'batch':>6}{'bench':>7}{'s/epoch':>9}{'train img/s':>12}"
         f"{'GPU util':>10}{'peak mem':>10}")
    emit("-" * 78)
    for a, d in res.items():
        util = f"{d['util']:.1f}%" if d["util"] is not None else "n/a"
        mem = f"{d['mem']:.0f}MB" if d["mem"] is not None else "n/a"
        emit(f"{a:<16}{d['batch']:>6}{d['bench']:>7}{d['s']:>9.2f}"
             f"{TRAIN_IMGS / d['s']:>8.0f} img/s{util:>10}{mem:>10}")
    emit("")
    for a, d in res.items():
        shown = d["diffs"][:12]
        tail = "" if len(d["diffs"]) <= 12 else f" ... ({len(d['diffs'])} epochs total)"
        emit(f"  {a:<16} per-epoch seconds: {shown}{tail}   steady samples={len(d['use'])}"
             + (f"   GPU samples={d['n_gpu']}" if d["n_gpu"] else "   no GPU samples"))

    # Reference arm = the combination actually configured in run_all.sh (batch=64 with
    # benchmark off, so this must stay in sync with run_all.sh). The speedup and the
    # "is it worth changing the config" call are both measured against it; if that arm is
    # missing, the first available arm is used instead.
    ref = None
    for a, d in res.items():
        if d["batch"] == 64 and d["bench"] == 0:
            ref = (a, d["s"])
            break
    if ref is None:
        a0 = next(iter(res))
        ref = (a0, res[a0]["s"])
    best = min(res.items(), key=lambda kv: kv[1]["s"])

    emit("")
    emit("=" * 78)
    emit("verdict")
    emit("=" * 78)
    emit(f"  baseline (current full config): {ref[0]}  {ref[1]:.2f} s/epoch")
    emit(f"  fastest measured arm         : {best[0]}  {best[1]['s']:.2f} s/epoch"
         f" (batch={best[1]['batch']}, benchmark={best[1]['bench']})")
    emit(f"  speedup vs baseline          : {ref[1] / best[1]['s']:.2f}x")
    emit(f"  extrapolated to {N_MODELS} models x {N_EPOCHS} epochs: baseline "
         f"{N_MODELS * N_EPOCHS * ref[1] / 3600:.2f} h  ->  fastest "
         f"{N_MODELS * N_EPOCHS * best[1]['s'] / 3600:.2f} h")
    gain = ref[1] / best[1]["s"]
    if gain >= 1.10:
        emit(f"  verdict: {(gain - 1) * 100:.1f}% faster (>=10%), so use batch={best[1]['batch']}, "
             f"benchmark={best[1]['bench']} for the full retrain.")
    else:
        emit(f"  verdict: only {(gain - 1) * 100:.1f}% faster than the baseline (<10%), within "
             f"run-to-run noise, so keep batch={res[ref[0]]['batch']}, "
             f"benchmark={res[ref[0]]['bench']} as is.")

    u = best[1]["util"]
    if u is not None and u < 50:
        emit(f"  note: the fastest arm averages only {u:.1f}% GPU utilization, so the GPU is still "
             f"starved; try batch=96/128 (the effective batch size nbs=64 will be exceeded).")
    if len(naive) < 4:
        emit(f"  note: only {len(naive)}/4 combinations were summarized; the missing arms still need a run.")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n[report] written to {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())