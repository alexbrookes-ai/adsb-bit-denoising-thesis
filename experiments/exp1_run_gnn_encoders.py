#!/usr/bin/env python3
"""
experiments/exp1_run_gnn_encoders.py

Experiment 1 runner for the SIX new GNN encoder variants.

Uses --run_name (exp1_run.py) to ensure unique output dirs even when YAML model_type
is the same across configs.

AoA YAMLs:
  - exp1_gnn_w8_base.yaml
  - exp1_gnn_w8_attn.yaml
  - exp1_gnn_sef_base.yaml
  - exp1_gnn_sef_attn.yaml

AoO YAMLs:
  - exp1_gnn_w8_sw.yaml
  - exp1_gnn_sef_sw.yaml

DROP-IN UPDATES (2026-01-06):
- Fix timestamp filtering: exp1_run.py logs ISO timestamps (YYYY-MM-DDTHH:MM:SS),
  so t0_iso must use isoformat not strftime with a space.
- Add --clean_results flag to wipe ONLY the relevant run folders before running
  (safer than rm -rf results/exp1).
- Deterministic per-rep seed: seed = base_seed + (rep-1) (was +rep).
- AoO run_name now includes k/stride so folders do not collide across k values
  when harness is used standalone.
- Harvest logic: treat variant as AoO if it contains _swx<k>_s<stride> (same),
  but also preserve base variant label.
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
from typing import List, Dict, Any, Optional

try:
    import pandas as pd
except Exception:
    pd = None

EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")

NEW_AOA_CONFIGS = [
    "exp1_gnn_w8_base.yaml",
    "exp1_gnn_w8_attn.yaml",
    "exp1_gnn_sef_base.yaml",
    "exp1_gnn_sef_attn.yaml",
]

NEW_AOO_CONFIGS = [
    "exp1_gnn_w8_sw.yaml",
    "exp1_gnn_sef_sw.yaml",
]

def load_yaml_safe(path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

def run_cmd(cmd_list, env=None, cwd=None):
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
    try:
        with open(run_one_path, "r", encoding="utf-8") as f:
            txt = f.read()
        return ("--ao_k" in txt) and ("--ao_stride" in txt)
    except Exception:
        return False

def exp1_run_supports_run_name(run_one_path):
    try:
        with open(run_one_path, "r", encoding="utf-8") as f:
            txt = f.read()
        return ("--run_name" in txt)
    except Exception:
        return False

def _label_from_cfg_path(cfg_path: str) -> str:
    bn = os.path.basename(cfg_path)
    bn = re.sub(r"\.ya?ml$", "", bn)
    bn = re.sub(r"^exp1_", "", bn)
    return bn

def _maybe_clean_results(out_root: str, run_names: List[str]):
    """
    Delete only the specific variant folders under out_root.
    This is safer than removing all of results/exp1.
    """
    for rn in sorted(set(run_names)):
        p = os.path.join(out_root, rn)
        if os.path.isdir(p):
            print(f"[CLEAN] rm -rf {p}")
            subprocess.run(["rm", "-rf", p], check=False)

def harvest_eval_csvs(out_root, t0_iso: Optional[str] = None):
    rows: List[Dict[str, Any]] = []
    pattern = os.path.join(out_root, "*", "eval.csv")
    for eval_path in glob.glob(pattern):
        variant_dir = os.path.dirname(eval_path)
        variant_name = os.path.basename(variant_dir)

        mode = "AoO" if "_swx" in variant_name else "AoA"

        ao_k = None
        ao_stride = None
        m = re.search(r"_swx(\d+)_s(\d+)", variant_name)
        if m:
            ao_k = int(m.group(1))
            ao_stride = int(m.group(2))

        def _add_row(rec):
            ts_val = rec.get("timestamp", rec.get("time", ""))

            # exp1_run.py uses ISO timestamps like 2026-01-06T22:06:31
            if t0_iso and ts_val:
                try:
                    if str(ts_val) < t0_iso:
                        return
                except Exception:
                    pass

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
                "variant": variant_name,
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
    ap.add_argument("--configs_dir", default=CFG_DIR)
    ap.add_argument("--run_one_path", default=os.path.join(EXP_DIR, "exp1_run.py"))

    ap.add_argument("--ao_k", type=int, nargs="*", default=[4])
    ap.add_argument("--ao_stride", type=int, default=None)

    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--gpu_memory_limit_mb", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)
    ap.add_argument("--use_mixed_precision", action="store_true", default=False)

    ap.add_argument("--bers", type=int, nargs="*", default=[10, 20, 30, 40])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)

    ap.add_argument("--skip_aoa", action="store_true")
    ap.add_argument("--skip_aoo", action="store_true")

    ap.add_argument("--clean_dir", type=str, default=None)
    ap.add_argument("--noise_dir", type=str, default=None)

    # NEW
    ap.add_argument(
        "--clean_results",
        action="store_true",
        help="Delete prior run folders for this sweep under results/exp1 before running.",
    )

    args = ap.parse_args()

    base_yaml = os.path.join(args.configs_dir, "base.yaml")
    if not os.path.exists(base_yaml):
        sys.exit(f"[ERROR] base.yaml not found at {base_yaml}")

    base_cfg = load_yaml_safe(base_yaml)
    out_root = base_cfg.get("paths", {}).get("out_root", os.path.join("results", "exp1"))
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = args.ao_stride if args.ao_stride is not None else base_rf

    aoa_cfg_paths = [os.path.join(args.configs_dir, c) for c in NEW_AOA_CONFIGS]
    aoo_cfg_paths = [os.path.join(args.configs_dir, c) for c in NEW_AOO_CONFIGS]

    passthrough = []
    if args.epochs is not None: passthrough += ["--epochs", str(args.epochs)]
    if args.batch_size is not None: passthrough += ["--batch_size", str(args.batch_size)]
    if args.gpu_memory_limit_mb is not None: passthrough += ["--gpu_memory_limit_mb", str(args.gpu_memory_limit_mb)]
    if args.max_train_windows is not None: passthrough += ["--max_train_windows", str(args.max_train_windows)]
    if args.use_mixed_precision: passthrough += ["--use_mixed_precision"]
    if args.clean_dir is not None: passthrough += ["--clean_dir", args.clean_dir]
    if args.noise_dir is not None: passthrough += ["--noise_dir", args.noise_dir]

    # IMPORTANT: use ISO format to match exp1_run.py timestamps (YYYY-MM-DDTHH:MM:SS)
    t0_iso = datetime.now().isoformat(timespec="seconds")

    ao_flags_ok = exp1_run_supports_ao_flags(args.run_one_path)
    run_name_ok = exp1_run_supports_run_name(args.run_one_path)
    if not run_name_ok:
        print("[ERROR] exp1_run.py does not support --run_name yet. Apply the exp1_run.py drop-in first.")
        sys.exit(2)

    # NEW: optionally clean only relevant folders
    if args.clean_results:
        run_names: List[str] = []

        # AoA names are just derived from cfg file (and do not include BER/rep)
        for cfg in aoa_cfg_paths:
            if os.path.isfile(cfg):
                run_names.append(_label_from_cfg_path(cfg))

        # AoO names must include k/stride because exp1_run.py will create folder name
        # as <run_name>_swx{k}_s{stride} when --ao_k is used.
        for cfg in aoo_cfg_paths:
            if os.path.isfile(cfg):
                base_run = _label_from_cfg_path(cfg)
                for k in args.ao_k:
                    run_names.append(f"{base_run}_swx{int(k)}_s{int(ao_stride)}")

        _maybe_clean_results(out_root=out_root, run_names=run_names)

    # Stage 1: AoA
    if not args.skip_aoa:
        print("\n=== Stage 1: AoA (new GNN encoders) ===")
        for ber in args.bers:
            for rep in range(1, args.repeats + 1):
                seed_val = int(args.seed) + (rep - 1)
                for cfg in aoa_cfg_paths:
                    if not os.path.isfile(cfg):
                        continue
                    run_name = _label_from_cfg_path(cfg)
                    cmd = [
                        sys.executable, args.run_one_path,
                        "--config", cfg,
                        "--run_name", run_name,
                        "--ber_exact", str(int(ber)),
                        "--seed", str(seed_val),
                    ] + passthrough
                    rc, _ = run_cmd(cmd)
                    if rc != 0:
                        print(f"[WARN] AoA run failed for {cfg} (BER={ber}, rep={rep})")
    else:
        print("\n[INFO] Skipping AoA stage as requested.")

    # Stage 2: AoO
    if not args.skip_aoo:
        print("\n=== Stage 2: AoO (superwindow) ===")
        if not ao_flags_ok:
            print("[ERROR] exp1_run.py does not appear to support --ao_k/--ao_stride; cannot guarantee _swx naming.")
            sys.exit(2)

        candidates = [c for c in aoo_cfg_paths if os.path.isfile(c)]
        if not candidates:
            print("[WARN] No AoO configs found.")
        else:
            for cfg in candidates:
                base_run = _label_from_cfg_path(cfg)  # e.g. gnn_w8_sw
                for k in args.ao_k:
                    for ber in args.bers:
                        for rep in range(1, args.repeats + 1):
                            seed_val = int(args.seed) + (rep - 1)
                            # NOTE: --run_name is the base; exp1_run.py will append _swx{k}_s{stride} to folder name
                            cmd = [
                                sys.executable, args.run_one_path,
                                "--config", cfg,
                                "--run_name", base_run,
                                "--ao_k", str(int(k)),
                                "--ao_stride", str(int(ao_stride)),
                                "--ber_exact", str(int(ber)),
                                "--seed", str(seed_val),
                            ] + passthrough
                            rc, _ = run_cmd(cmd)
                            if rc != 0:
                                print(f"[WARN] AoO run failed for {cfg} (k={k}, stride={ao_stride}, BER={ber}, rep={rep})")
    else:
        print("\n[INFO] Skipping AoO stage as requested.")

    # Harvest
    print("\n=== Harvesting results ===")
    rows = harvest_eval_csvs(out_root=out_root, t0_iso=t0_iso)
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

    # Aggregation
    groups = defaultdict(list)
    for r in rows:
        key = (r.get("mode"), r.get("variant"), r.get("ber"), r.get("ao_k"), r.get("ao_stride"), r.get("receptive_field"))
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

    agg_csv = os.path.join(out_root, f"gnnenc_summary_agg_{ts}.csv")
    with open(agg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "variant", "rf", "k", "stride", "ber", "n", "mean_rmse", "std_rmse"])
        writer.writeheader()
        for a in sorted(agg, key=lambda x: (x["mode"], x["variant"], (x["ber"] if x["ber"] is not None else 10**9))):
            writer.writerow(a)
    print(f"[WROTE] {agg_csv}")

    print("\n=== Aggregated (mean ± std) ===")
    print("Mode  Variant                              BER   n      mean±std")
    print("------------------------------------------------------------------")
    for a in sorted(agg, key=lambda x: (x["mode"], x["variant"], (x["ber"] if x["ber"] is not None else 10**9))):
        ber_str = f"{a['ber']}%" if a["ber"] is not None else "-"
        print(f"{a['mode']:<5} {a['variant']:<34} {ber_str:>4}  {a['n']:>3}   {a['mean_rmse']:.6f} ± {a['std_rmse']:.6f}")

if __name__ == "__main__":
    main()
