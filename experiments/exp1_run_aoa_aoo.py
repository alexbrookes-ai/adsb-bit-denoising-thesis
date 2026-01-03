#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py

Convenience runner for Experiment 1 apples-to-apples (AoA) and apples-to-oranges (AoO)
comparisons across multiple exact BER levels and repeated trials.

What it does:
  • Runs AoA across all variants (cnn, gnn, cnn_attn, gnn_attn) by invoking exp1_run.py.
  • Runs AoO for attention variants (cnn_attn, gnn_attn) by invoking exp1_run.py with
    --ao_k / --ao_stride if exp1_run.py supports those flags.
  • Supports multi-BER evaluation via --bers (e.g., 10 20 30 40) using --ber_exact.
  • Supports repeated trials per BER via --repeats (bumps --seed each repeat).
  • Gathers results from per-variant eval.csv files created by exp1_run.py (only rows
    written after this script starts), tags them with mode (AoA/AoO), ao_k/ao_stride,
    prints a table, and stores both raw and aggregated summaries under out_root.

Usage example:
  python experiments/exp1_run_aoa_aoo.py \
    --bers 10 20 30 40 --repeats 5 \
    --ao_k 4 --ao_stride 33 \
    --epochs 30 --batch_size 32 --max_train_windows 256
"""

import os
import re
import sys
import csv
import json
import glob
import shlex
import math
import argparse
import subprocess
from datetime import datetime

try:
    import pandas as pd
except Exception:
    pd = None  # degrade gracefully if pandas isn't available

# Paths for "inside experiments" placement
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")

DEFAULT_CONFIGS = [
    "exp1_cnn.yaml",
    "exp1_gnn.yaml",
    "exp1_cnn_attn.yaml",
    "exp1_gnn_attn.yaml",
]

ATTN_CONFIGS = [
    "exp1_cnn_attn_swx4_s33.yaml",
    "exp1_gnn_attn_swx4_s33.yaml",
]


def load_yaml_safe(path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_cmd(cmd_list, env=None, cwd=None):
    """Run a subprocess, streaming output; return (rc, stdout_tail_lines)."""
    print(f"\n[RUN] {' '.join(shlex.quote(c) for c in cmd_list)}")
    proc = subprocess.Popen(
        cmd_list,
        cwd=cwd or REPO_ROOT,
        env=env or os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    tail_lines = []
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail_lines.append(line.rstrip("\n"))
            if len(tail_lines) > 50:
                tail_lines.pop(0)
    finally:
        proc.wait()
    return proc.returncode, tail_lines


def exp1_run_supports_ao_flags(run_one_path):
    """Robust detection without relying on truncated --help output."""
    try:
        with open(run_one_path, "r", encoding="utf-8") as f:
            txt = f.read()
        return ("--ao_k" in txt) and ("--ao_stride" in txt)
    except Exception:
        return False


def harvest_eval_csvs(out_root, t0_iso=None):
    """
    Find '*/*/eval.csv' under out_root, harvest rows (optionally filter by timestamp >= t0_iso),
    and enrich with mode (AoA/AoO), ao_k, ao_stride, ber, and out_dir.
    """
    rows = []
    pattern = os.path.join(out_root, "*", "eval.csv")
    for eval_path in glob.glob(pattern):
        variant_dir = os.path.dirname(eval_path)
        variant_name = os.path.basename(variant_dir)

        # Heuristic: AoO directories contain superwindow suffix like _swx4_s33
        mode = "AoO" if "_swx" in variant_name else "AoA"

        ao_k = None
        ao_stride = None
        m = re.search(r"_swx(\d+)_s(\d+)", variant_name)
        if m:
            ao_k = int(m.group(1))
            ao_stride = int(m.group(2))

        def _add_row(rec):
            # Timestamp column could be 'timestamp' or 'time' depending on writer
            ts_val = rec.get("timestamp", rec.get("time", ""))
            if t0_iso and ts_val and str(ts_val) < t0_iso:
                return

            # BER lives in 'ber_limit' column in our per-run logs (exact if --ber_exact was used)
            # Try multiple possible BER column names
            ber_raw = (
                rec.get("ber_exact", None) or
                rec.get("ber", None) or
                rec.get("ber_percent", None) or
                rec.get("ber_limit", None)  # fallback
            )
            try:
                ber_val = int(float(ber_raw)) if ber_raw not in ("", None) else None
            except Exception:
                ber_val = None

            rmse_val = rec.get("rmse", None)
            rmse_val = float(rmse_val) if (rmse_val not in (None, "",)) else None

            rows.append({
                "timestamp": str(ts_val),
                "variant": variant_name,  # directory name (may include _swx*_s*)
                "model_type": rec.get("model_type", ""),
                "receptive_field": rec.get("receptive_field", rec.get("rf", "")),
                "ber": ber_val,
                "rmse": rmse_val,
                "mode": mode,
                "ao_k": ao_k,
                "ao_stride": ao_stride,
                "out_dir": variant_dir,
                "source": eval_path,
            })

        # Read CSV (pandas preferred, csv fallback)
        if pd is not None:
            try:
                df = pd.read_csv(eval_path)
                # normalize potential column names
                if "timestamp" not in df.columns:
                    for c in df.columns:
                        if c.lower() == "time":
                            df.rename(columns={c: "timestamp"}, inplace=True)
                            break
                for _, r in df.iterrows():
                    _add_row(r)
            except Exception as e:
                print(f"[WARN] pandas failed on {eval_path}: {e}; falling back to csv.")
                with open(eval_path, newline="") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        _add_row(r)
        else:
            with open(eval_path, newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    _add_row(r)

    return rows


def print_summary_table(rows):
    if not rows:
        print("\n[WARN] No results harvested.")
        return
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            r["mode"],
            r["variant"],
            (r.get("ber") if r.get("ber") is not None else 10**9),
            (r.get("ao_k") if r.get("ao_k") is not None else 10**9),
            (r.get("ao_stride") if r.get("ao_stride") is not None else 10**9),
            (r.get("rmse") if r.get("rmse") is not None else 10**9),
        ),
    )
    print("\n=== Apples-to-Apples / Apples-to-Oranges Summary (RAW rows) ===")
    header = f"{'Mode':<4}  {'Variant':<28} {'RF':>4}  {'AoK':>3}  {'Stride':>6}  {'BER':>4}  {'RMSE':>10}  {'Dir'}"
    print(header)
    print("-" * len(header))
    for r in rows_sorted:
        rmse_str = f"{r['rmse']:.6f}" if r.get("rmse") is not None else "-"
        rf_str = str(r.get("receptive_field", ""))
        print(
            f"{r['mode']:<4}  {r['variant']:<28} {rf_str:>4}  "
            f"{str(r.get('ao_k') or '-'):>3}  {str(r.get('ao_stride') or '-'):>6}  "
            f"{(str(r.get('ber')) if r.get('ber') is not None else '-'):>4}  "
            f"{rmse_str:>10}  {r['out_dir']}"
        )


def main():
    ap = argparse.ArgumentParser(description="Run AoA + AoO comparisons and collect results.")
    ap.add_argument("--configs_dir", default=CFG_DIR, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--run_one_path", default=os.path.join(EXP_DIR, "exp1_run.py"),
                    help="Path to exp1_run.py")
    ap.add_argument("--ao_k", type=int, nargs="*", default=[4],
                    help="List of K (num_windows) for apples-to-oranges attention runs")
    ap.add_argument("--ao_stride", type=int, default=None,
                    help="Stride for superwindows; default = base receptive_field from base.yaml")
    # Common knobs to pass through
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--gpu_memory_limit_mb", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)
    ap.add_argument("--use_mixed_precision", action="store_true", default=False)
    # Multi-BER + repeats
    ap.add_argument("--bers", type=int, nargs="*", default=[10, 20, 30, 40],
                    help="Exact BER%% values to test (e.g., --bers 10 20 30 40)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Independent runs per BER per variant (varying seed/file)")
    ap.add_argument("--seed", type=int, default=1337,
                    help="Base seed; each repeat uses base+rep")
    # Skips
    ap.add_argument("--skip_aoa", action="store_true", help="Skip apples-to-apples stage")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip apples-to-oranges stage")
    # Optional explicit data dirs (forwarded)
    ap.add_argument("--clean_dir", type=str, default=None)
    ap.add_argument("--noise_dir", type=str, default=None)

    args = ap.parse_args()

    # Resolve base config + out_root
    base_yaml = os.path.join(args.configs_dir, "base.yaml")
    if not os.path.exists(base_yaml):
        sys.exit(f"[ERROR] base.yaml not found at {base_yaml}")

    base_cfg = load_yaml_safe(base_yaml)
    out_root = base_cfg.get("paths", {}).get("out_root", os.path.join("results", "exp1"))
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = args.ao_stride if args.ao_stride is not None else base_rf

    cfg_paths = [os.path.join(args.configs_dir, c) for c in DEFAULT_CONFIGS]
    attn_cfg_paths = [os.path.join(args.configs_dir, c) for c in ATTN_CONFIGS]

    # Pass-through args common to runs
    passthrough = []
    if args.epochs is not None: passthrough += ["--epochs", str(args.epochs)]
    if args.batch_size is not None: passthrough += ["--batch_size", str(args.batch_size)]
    if args.gpu_memory_limit_mb is not None: passthrough += ["--gpu_memory_limit_mb", str(args.gpu_memory_limit_mb)]
    if args.max_train_windows is not None: passthrough += ["--max_train_windows", str(args.max_train_windows)]
    if args.use_mixed_precision: passthrough += ["--use_mixed_precision"]
    if args.clean_dir is not None: passthrough += ["--clean_dir", args.clean_dir]
    if args.noise_dir is not None: passthrough += ["--noise_dir", args.noise_dir]

    # Stage 0 timestamp filter (only include new rows)
    t0 = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # -----------------------------
    # Stage 1: Apples-to-Apples
    # -----------------------------
    if not args.skip_aoa:
        print("\n=== Stage 1: Apples-to-Apples (AoA) ===")
        for ber in args.bers:
            for rep in range(1, args.repeats + 1):
                seed_val = int(args.seed) + rep
                for cfg in cfg_paths:
                    cmd = [sys.executable, args.run_one_path, "--config", cfg,
                           "--ber_exact", str(int(ber)), "--seed", str(seed_val)] + passthrough
                    rc, _ = run_cmd(cmd)
                    if rc != 0:
                        print(f"[WARN] AoA run failed for {cfg} (BER={ber}, rep={rep})")
    else:
        print("\n[INFO] Skipping AoA stage as requested.")

    # -----------------------------
    # Stage 2: Apples-to-Oranges (attention only)
    # -----------------------------
    if not args.skip_aoo:
        print("\n=== Stage 2: Apples-to-Oranges (AoO) on attention variants ===")
        if exp1_run_supports_ao_flags(args.run_one_path):
            for cfg in attn_cfg_paths:
                for k in args.ao_k:
                    for ber in args.bers:
                        for rep in range(1, args.repeats + 1):
                            seed_val = int(args.seed) + rep
                            cmd = [
                                sys.executable, args.run_one_path,
                                "--config", cfg,
                                "--ao_k", str(int(k)),
                                "--ao_stride", str(int(ao_stride)),
                                "--ber_exact", str(int(ber)),
                                "--seed", str(seed_val),
                            ] + passthrough
                            rc, _ = run_cmd(cmd)
                            if rc != 0:
                                print(f"[WARN] AoO run failed for {cfg} (k={k}, stride={ao_stride}, BER={ber}, rep={rep})")
        else:
            print("[WARN] exp1_run.py does not appear to support --ao_k / --ao_stride; skipping AoO stage.")
    else:
        print("\n[INFO] Skipping AoO stage as requested.")

    # -----------------------------
    # Harvest + Save Summary
    # -----------------------------
    print("\n=== Harvesting results ===")
    rows = harvest_eval_csvs(out_root=out_root, t0_iso=t0)
    if not rows:
        print("[WARN] No new eval.csv rows found under", out_root)
        return

    print_summary_table(rows)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(out_root, exist_ok=True)

    out_csv = os.path.join(out_root, f"ao_summary_{ts}.csv")
    fieldnames = [
        "timestamp", "mode", "variant", "model_type",
        "receptive_field", "ber", "ao_k", "ao_stride",
        "rmse", "out_dir", "source"
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"\n[WROTE] {out_csv}")

    out_json = out_csv.replace(".csv", ".json")
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[WROTE] {out_json}")

    # -----------------------------
    # Aggregated summary (mean ± std by (mode, variant, BER, ao_k, ao_stride))
    # -----------------------------
    # group
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        key = (
            r.get("mode"),
            r.get("variant"),
            r.get("ber"),
            r.get("ao_k"),
            r.get("ao_stride"),
            r.get("receptive_field"),
        )
        if r.get("rmse") is not None:
            groups[key].append(float(r["rmse"]))

    agg = []
    for (mode, variant, ber, k, stride, rf), vals in groups.items():
        if not vals:
            continue
        mean = float(sum(vals) / len(vals))
        var = float(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
        agg.append({
            "mode": mode, "variant": variant, "rf": rf, "k": k, "stride": stride,
            "ber": ber, "n": len(vals), "mean_rmse": mean, "std_rmse": math.sqrt(var)
        })

    agg_csv = os.path.join(out_root, f"ao_summary_agg_{ts}.csv")
    with open(agg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode","variant","rf","k","stride","ber","n","mean_rmse","std_rmse"])
        writer.writeheader()
        for a in sorted(agg, key=lambda x: (x["mode"], x["variant"], (x["ber"] if x["ber"] is not None else 10**9))):
            writer.writerow(a)
    print(f"[WROTE] {agg_csv}")

    print("\n=== Aggregated (mean ± std) ===")
    print("Mode  Variant                      BER   n      mean±std")
    print("--------------------------------------------------------")
    for a in sorted(agg, key=lambda x: (x["mode"], x["variant"], (x["ber"] if x["ber"] is not None else 10**9))):
        ber_str = f"{a['ber']}%" if a["ber"] is not None else "-"
        print(f"{a['mode']:<5} {a['variant']:<28} {ber_str:>4}  {a['n']:>3}   "
              f"{a['mean_rmse']:.6f} ± {a['std_rmse']:.6f}")


if __name__ == "__main__":
    main()

