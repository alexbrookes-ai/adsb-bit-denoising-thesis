#!/usr/bin/env python3
"""
experiments/exp1_run_gnn_encoders.py

Experiment 1 runner for the SIX new GNN encoder variants.

It runs:
  - AoA: base (no superwindow) variants
  - AoO: superwindow variants (using dedicated SW YAMLs if present; OR optionally
         reusing attn YAMLs with --ao_k/--ao_stride)

Expected YAMLs under experiments/configs (edit lists below if needed):

AoA (no superwindow):
  - exp1_gnn_w8_base.yaml
  - exp1_gnn_w8_attn.yaml
  - exp1_gnn_sef_base.yaml
  - exp1_gnn_sef_attn.yaml

AoO (superwindow):
  - exp1_gnn_w8_sw.yaml
  - exp1_gnn_sef_sw.yaml

Notes:
  - This script invokes experiments/exp1_run.py for training/eval.
  - It harvests eval.csv rows written after the script starts and prints + saves summaries.
  - AoO mode detection is based on output directory suffix "_swxK_sStride" that exp1_run.py
    adds when called with --ao_k (recommended). If you ONLY rely on SW YAMLs and do not pass
    --ao_k, your run dirs may not contain "_swx..." and AoO rows could be mislabeled as AoA.
    Therefore: by default, AoO stage ALSO passes --ao_k/--ao_stride (if supported), even when
    using SW YAMLs, to guarantee correct naming + harvesting.

Usage:
  python experiments/exp1_run_gnn_encoders.py \
    --bers 10 20 30 40 --repeats 5 \
    --epochs 30 --batch_size 32 --max_train_windows 256 \
    --ao_k 4 --ao_stride 33

If you want to skip AoO:
  --skip_aoo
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
from collections import defaultdict

try:
    import pandas as pd
except Exception:
    pd = None  # degrade gracefully if pandas isn't available


# Paths for "inside experiments" placement
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")


# -------------------------
# Config lists (edit these filenames to match what you actually saved)
# -------------------------
# AoA (no superwindow)
NEW_AOA_CONFIGS = [
    # 4 x 8-bit words (w8)
    "exp1_gnn_w8_base.yaml",
    "exp1_gnn_w8_attn.yaml",
    # sign/exp/frac padded (sef)
    "exp1_gnn_sef_base.yaml",
    "exp1_gnn_sef_attn.yaml",
]

# AoO (superwindow)
NEW_AOO_CONFIGS = [
    "exp1_gnn_w8_sw.yaml",
    "exp1_gnn_sef_sw.yaml",
]


def load_yaml_safe(path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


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
            if len(tail_lines) > 60:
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
    Find '*/eval.csv' under out_root, harvest rows (optionally filter by timestamp >= t0_iso),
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
            ts_val = rec.get("timestamp", rec.get("time", ""))
            if t0_iso and ts_val and str(ts_val) < t0_iso:
                return

            ber_raw = (
                rec.get("ber_exact", None) or
                rec.get("ber", None) or
                rec.get("ber_percent", None) or
                rec.get("ber_limit", None)
            )
            try:
                ber_val = int(float(ber_raw)) if ber_raw not in ("", None) else None
            except Exception:
                ber_val = None

            rmse_val = rec.get("rmse", None)
            rmse_val = float(rmse_val) if (rmse_val not in (None, "",)) else None

            rows.append({
                "timestamp": str(ts_val),
                "variant": variant_name,  # output dir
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

        if pd is not None:
            try:
                df = pd.read_csv(eval_path)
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
    print("\n=== GNN Encoder Sweep Summary (RAW rows) ===")
    header = f"{'Mode':<4}  {'Variant':<34} {'RF':>4}  {'AoK':>3}  {'Stride':>6}  {'BER':>4}  {'RMSE':>10}  {'Dir'}"
    print(header)
    print("-" * len(header))
    for r in rows_sorted:
        rmse_str = f"{r['rmse']:.6f}" if r.get("rmse") is not None else "-"
        rf_str = str(r.get("receptive_field", ""))
        print(
            f"{r['mode']:<4}  {r['variant']:<34} {rf_str:>4}  "
            f"{str(r.get('ao_k') or '-'):>3}  {str(r.get('ao_stride') or '-'):>6}  "
            f"{(str(r.get('ber')) if r.get('ber') is not None else '-'):>4}  "
            f"{rmse_str:>10}  {r['out_dir']}"
        )


def main():
    ap = argparse.ArgumentParser(description="Run Exp1 AoA + AoO over new GNN encoder variants and collect results.")
    ap.add_argument("--configs_dir", default=CFG_DIR, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--run_one_path", default=os.path.join(EXP_DIR, "exp1_run.py"),
                    help="Path to exp1_run.py")

    # AoO controls
    ap.add_argument("--ao_k", type=int, nargs="*", default=[4],
                    help="List of K (num_windows) for AoO runs")
    ap.add_argument("--ao_stride", type=int, default=None,
                    help="Stride for superwindows; default = base receptive_field from base.yaml")
    ap.add_argument("--force_ao_flags_for_aoo", action="store_true", default=True,
                    help="For AoO, also pass --ao_k/--ao_stride to ensure exp1_run naming uses _swxK_sStride.")
    ap.add_argument("--aoo_only_attn", action="store_true", default=False,
                    help="If true, AoO uses only configs whose filename contains 'attn'. Default: false.")

    # Common knobs to pass through
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--gpu_memory_limit_mb", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)
    ap.add_argument("--use_mixed_precision", action="store_true", default=False)

    # Multi-BER + repeats
    ap.add_argument("--bers", type=int, nargs="*", default=[10, 20, 30, 40],
                    help="Exact BER%% values to test")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Independent runs per BER per variant (varying seed/file)")
    ap.add_argument("--seed", type=int, default=1337,
                    help="Base seed; each repeat uses base+rep")

    # Skips
    ap.add_argument("--skip_aoa", action="store_true", help="Skip AoA stage")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip AoO stage")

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

    # Build config paths
    aoa_cfg_paths = [os.path.join(args.configs_dir, c) for c in NEW_AOA_CONFIGS]
    aoo_cfg_paths = [os.path.join(args.configs_dir, c) for c in NEW_AOO_CONFIGS]

    # Validate config existence (warn only)
    def _warn_missing(paths, label):
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            print(f"[WARN] Missing {label} configs:")
            for m in missing:
                print("  -", m)

    _warn_missing(aoa_cfg_paths, "AoA")
    _warn_missing(aoo_cfg_paths, "AoO")

    # Pass-through args common to runs
    passthrough = []
    if args.epochs is not None: passthrough += ["--epochs", str(args.epochs)]
    if args.batch_size is not None: passthrough += ["--batch_size", str(args.batch_size)]
    if args.gpu_memory_limit_mb is not None: passthrough += ["--gpu_memory_limit_mb", str(args.gpu_memory_limit_mb)]
    if args.max_train_windows is not None: passthrough += ["--max_train_windows", str(args.max_train_windows)]
    if args.use_mixed_precision: passthrough += ["--use_mixed_precision"]
    if args.clean_dir is not None: passthrough += ["--clean_dir", args.clean_dir]
    if args.noise_dir is not None: passthrough += ["--noise_dir", args.noise_dir]

    # Only include new rows (by timestamp) produced after script starts
    t0 = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Ao flags support
    ao_flags_ok = exp1_run_supports_ao_flags(args.run_one_path)

    # -----------------------------
    # Stage 1: AoA
    # -----------------------------
    if not args.skip_aoa:
        print("\n=== Stage 1: AoA (new GNN encoders) ===")
        for ber in args.bers:
            for rep in range(1, args.repeats + 1):
                seed_val = int(args.seed) + rep
                for cfg in aoa_cfg_paths:
                    if not os.path.isfile(cfg):
                        continue
                    cmd = [
                        sys.executable, args.run_one_path,
                        "--config", cfg,
                        "--ber_exact", str(int(ber)),
                        "--seed", str(seed_val),
                    ] + passthrough
                    rc, _ = run_cmd(cmd)
                    if rc != 0:
                        print(f"[WARN] AoA run failed for {cfg} (BER={ber}, rep={rep})")
    else:
        print("\n[INFO] Skipping AoA stage as requested.")

    # -----------------------------
    # Stage 2: AoO (superwindow)
    # -----------------------------
    if not args.skip_aoo:
        print("\n=== Stage 2: AoO (superwindow) ===")
        if not ao_flags_ok and args.force_ao_flags_for_aoo:
            print("[WARN] exp1_run.py does not appear to support --ao_k/--ao_stride. "
                  "AoO will run using SW YAMLs only; output dirs may not include _swxK_sStride.")
        # Candidate AoO configs
        candidates = [c for c in aoo_cfg_paths if os.path.isfile(c)]
        if args.aoo_only_attn:
            candidates = [c for c in candidates if ("attn" in os.path.basename(c))]

        if not candidates:
            print("[WARN] No AoO configs selected/found. Check NEW_AOO_CONFIGS or filenames on disk.")
        else:
            for cfg in candidates:
                for k in args.ao_k:
                    for ber in args.bers:
                        for rep in range(1, args.repeats + 1):
                            seed_val = int(args.seed) + rep
                            cmd = [
                                sys.executable, args.run_one_path,
                                "--config", cfg,
                                "--ber_exact", str(int(ber)),
                                "--seed", str(seed_val),
                            ] + passthrough

                            # Ensure exp1_run creates _swxK_sStride run naming (recommended)
                            if args.force_ao_flags_for_aoo and ao_flags_ok:
                                cmd += ["--ao_k", str(int(k)), "--ao_stride", str(int(ao_stride))]

                            rc, _ = run_cmd(cmd)
                            if rc != 0:
                                print(f"[WARN] AoO run failed for {cfg} (k={k}, stride={ao_stride}, BER={ber}, rep={rep})")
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

    out_csv = os.path.join(out_root, f"gnnenc_summary_{ts}.csv")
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
    # Aggregated summary (mean ± std)
    # group by (mode, variant, BER, ao_k, ao_stride, receptive_field)
    # -----------------------------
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
            "mode": mode,
            "variant": variant,
            "rf": rf,
            "k": k,
            "stride": stride,
            "ber": ber,
            "n": len(vals),
            "mean_rmse": mean,
            "std_rmse": math.sqrt(var),
        })

    agg_csv = os.path.join(out_root, f"gnnenc_summary_agg_{ts}.csv")
    with open(agg_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["mode", "variant", "rf", "k", "stride", "ber", "n", "mean_rmse", "std_rmse"]
        )
        writer.writeheader()
        for a in sorted(agg, key=lambda x: (x["mode"], x["variant"], (x["ber"] if x["ber"] is not None else 10**9))):
            writer.writerow(a)
    print(f"[WROTE] {agg_csv}")

    print("\n=== Aggregated (mean ± std) ===")
    print("Mode  Variant                              BER   n      mean±std")
    print("------------------------------------------------------------------")
    for a in sorted(agg, key=lambda x: (x["mode"], x["variant"], (x["ber"] if x["ber"] is not None else 10**9))):
        ber_str = f"{a['ber']}%" if a["ber"] is not None else "-"
        mean = a["mean_rmse"]
        std = a["std_rmse"]
        print(f"{a['mode']:<5} {a['variant']:<34} {ber_str:>4}  {a['n']:>3}   {mean:.6f} ± {std:.6f}")


if __name__ == "__main__":
    main()
