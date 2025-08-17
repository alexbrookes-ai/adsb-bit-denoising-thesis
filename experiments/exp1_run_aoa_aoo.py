#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py

Convenience runner for exp1 apples-to-apples (AoA) and apples-to-oranges (AoO) comparisons.

What it does:
  1) Runs AoA across all variants via exp1_run_all.py (fallback to per-config exp1_run.py).
  2) Runs AoO for attention variants (cnn_attn, gnn_attn) via exp1_run.py with --ao_k / --ao_stride
     IF those flags are supported; otherwise AoO is skipped with a warning.
  3) Gathers results from per-variant eval.csv files created by exp1_run.py, tags them with AoA/AoO,
     prints a compact table, and stores a combined CSV/JSON summary under out_root.

Usage examples:
  # Default: AoA + AoO with K={4}, stride=base_rf
  python experiments/run_aoa_aoo.py

  # Specify AoO K values and stride explicitly, also limit windows
  python experiments/run_aoa_aoo.py --ao_k 2 4 8 --ao_stride 33 --max_train_windows 256

  # Pass common training knobs through to AoA and AoO runs
  python experiments/run_aoa_aoo.py --epochs 30 --batch_size 32 --gpu_memory_limit_mb 6144

Notes:
- Assumes configs live at experiments/configs/{exp1_cnn.yaml, exp1_gnn.yaml, exp1_cnn_attn.yaml, exp1_gnn_attn.yaml}.
- Reads base.yaml to discover out_root and base receptive_field (if ao_stride not provided).
- Results are harvested from per-variant eval.csv files under out_root.
"""

import os
import re
import sys
import csv
import json
import glob
import shlex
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
    "exp1_cnn_attn.yaml",
    "exp1_gnn_attn.yaml",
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
    """Detect whether exp1_run.py supports --ao_k / --ao_stride by checking its --help."""
    try:
        rc, out = run_cmd([sys.executable, run_one_path, "--help"])
        if rc == 0:
            help_text = "\n".join(out)
            return ("--ao_k" in help_text) and ("--ao_stride" in help_text)
    except Exception:
        pass
    return False

def harvest_eval_csvs(out_root, t0_iso=None):
    """
    Find '*/*/eval.csv' under out_root, harvest rows (optionally filter by timestamp >= t0_iso),
    and enrich with mode (AoA/AoO), ao_k, ao_stride, and out_dir.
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
            rows.append({
                "timestamp": str(rec.get("timestamp", rec.get("time", ""))),
                "variant": variant_name,
                "model_type": rec.get("model_type", ""),
                "receptive_field": rec.get("receptive_field", rec.get("rf", "")),
                "ber_limit": rec.get("ber_limit", ""),
                "rmse": (float(rec.get("rmse")) if rec.get("rmse") not in (None, "",) else None),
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
                ts_col = None
                for c in df.columns:
                    if c.lower() in ("timestamp", "time"):
                        ts_col = c
                        break
                if t0_iso and ts_col:
                    df = df[df[ts_col] >= t0_iso]
                for _, r in df.iterrows():
                    _add_row(r)
            except Exception as e:
                print(f"[WARN] pandas failed on {eval_path}: {e}; falling back to csv.")
                with open(eval_path, newline="") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        ts_val = r.get("timestamp", "") or r.get("time", "")
                        if t0_iso and ts_val and ts_val < t0_iso:
                            continue
                        _add_row(r)
        else:
            with open(eval_path, newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    ts_val = r.get("timestamp", "") or r.get("time", "")
                    if t0_iso and ts_val and ts_val < t0_iso:
                        continue
                    _add_row(r)

    return rows

def print_summary_table(rows):
    if not rows:
        print("\n[WARN] No results harvested.")
        return
    rows_sorted = sorted(rows, key=lambda r: (r["mode"], r["variant"], r.get("rmse") if r.get("rmse") is not None else 9e9))
    print("\n=== Apples-to-Apples / Apples-to-Oranges Summary ===")
    header = f"{'Mode':<4}  {'Variant':<24} {'RF':>4}  {'AoK':>3}  {'Stride':>6}  {'RMSE':>10}  {'Dir'}"
    print(header)
    print("-" * len(header))
    for r in rows_sorted:
        rmse_str = f"{r['rmse']:.6f}" if r.get("rmse") is not None else "-"
        print(
            f"{r['mode']:<4}  {r['variant']:<24} {str(r.get('receptive_field','')):>4}  "
            f"{str(r.get('ao_k') or '-'):>3}  {str(r.get('ao_stride') or '-'):>6}  "
            f"{rmse_str:>10}  {r['out_dir']}"
        )

def main():
    ap = argparse.ArgumentParser(description="Run AoA + AoO comparisons and collect results.")
    ap.add_argument("--configs_dir", default=CFG_DIR, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--run_all_path", default=os.path.join(EXP_DIR, "exp1_run_all.py"),
                    help="Path to exp1_run_all.py")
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
    ap.add_argument("--skip_aoa", action="store_true", help="Skip apples-to-apples stage")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip apples-to-oranges stage")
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

    # Stage 0 timestamp filter (only include new rows)
    t0 = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # -----------------------------
    # Stage 1: Apples-to-Apples
    # -----------------------------
    if not args.skip_aoa:
        print("\n=== Stage 1: Apples-to-Apples (AoA) ===")
        if os.path.exists(args.run_all_path):
            # Try the aggregator first; fallback to per-config if it fails
            cmd = [sys.executable, args.run_all_path] + passthrough
            rc, _ = run_cmd(cmd)
            if rc != 0:
                print(f"[WARN] {os.path.basename(args.run_all_path)} exited with {rc}; falling back to per-config AoA.")
                for cfg in cfg_paths:
                    cmd = [sys.executable, args.run_one_path, "--config", cfg] + passthrough
                    run_cmd(cmd)
        else:
            print(f"[WARN] {args.run_all_path} not found; running per-config AoA.")
            for cfg in cfg_paths:
                cmd = [sys.executable, args.run_one_path, "--config", cfg] + passthrough
                run_cmd(cmd)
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
                    cmd = [
                        sys.executable, args.run_one_path,
                        "--config", cfg,
                        "--ao_k", str(k),
                        "--ao_stride", str(ao_stride),
                    ] + passthrough
                    run_cmd(cmd)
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
        "receptive_field", "ber_limit", "ao_k", "ao_stride",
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

if __name__ == "__main__":
    main()
