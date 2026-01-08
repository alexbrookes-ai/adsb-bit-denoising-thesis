#!/usr/bin/env python3
"""
experiments/exp1_run_gnn_encoders.py

Experiment 1 runner for the SIX new GNN encoder variants.

UPDATED DROP-IN (2026-01-08):
- Now follows the SAME logic as exp1_run_aoa_aoo.py:
  * Train each config ONCE on MIXED BER data via --config_override (no ber_exact loops)
  * Evaluate per-BER (10/20/30/40 by default) using eval_per_ber.csv produced by exp1_run.py
  * Consistent run_name behavior + optional safe cleanup of only relevant folders
  * Optional AoO superwindow runs for the *_sw configs (k/stride), like the AoA/AoO harness

AoA YAMLs:
  - exp1_gnn_w8_base.yaml
  - exp1_gnn_w8_attn.yaml
  - exp1_gnn_sef_base.yaml
  - exp1_gnn_sef_attn.yaml

AoO YAMLs:
  - exp1_gnn_w8_sw.yaml
  - exp1_gnn_sef_sw.yaml

Usage:
  python experiments/exp1_run_gnn_encoders.py [--repeats N] [--epochs E] [--eval_n_per_ber N]
"""

import os
import re
import sys
import csv
import json
import glob
import shlex
import math
import time
import argparse
import subprocess
import tempfile
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any, Optional

try:
    import pandas as pd
except Exception:
    pd = None

# Paths
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")

# New GNN configs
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


def load_yaml_safe(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def run_cmd(cmd_list: List[str], env=None, cwd=None):
    """Run subprocess, streaming output; return (rc, stdout_lines_tail)."""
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
    tail_lines: List[str] = []
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail_lines.append(line.rstrip("\n"))
            if len(tail_lines) > 200:
                tail_lines.pop(0)
    finally:
        proc.wait()
    return proc.returncode, tail_lines


def extract_param_count(lines: List[str]) -> Optional[str]:
    """Extract total parameter count from output."""
    for line in reversed(lines):
        if "Total params:" in line or "total params:" in line.lower():
            m = re.search(r"(?:Total|total)\s+params?:?\s*([\d,]+)", line, re.IGNORECASE)
            if m:
                return m.group(1)
    return None


def exp1_run_supports(flag: str, run_one_path: str) -> bool:
    try:
        with open(run_one_path, "r", encoding="utf-8") as f:
            txt = f.read()
        return flag in txt
    except Exception:
        return False


def _label_from_cfg_name(cfg_name: str) -> str:
    bn = os.path.basename(cfg_name)
    bn = re.sub(r"\.ya?ml$", "", bn)
    bn = re.sub(r"^exp1_", "", bn)
    return bn


def _maybe_clean_results(out_root: str, run_names: List[str]):
    """Delete only the specific variant folders under out_root."""
    for rn in sorted(set(run_names)):
        p = os.path.join(out_root, rn)
        if os.path.isdir(p):
            print(f"[CLEAN] rm -rf {p}")
            subprocess.run(["rm", "-rf", p], check=False)


def create_mixed_ber_config_override(
    bers: List[int],
    noise_types: List[str],
    window_cap: int = 256,
) -> Dict[str, Any]:
    """
    Override config to enable mixed-BER training + per-epoch curriculum cycling,
    and request stratified per-BER evaluation outputs.
    """
    return {
        "train_curriculum": {
            "enabled": True,
            "per_epoch": True,
            "bers": list(map(int, bers)),
            "noise_types": list(noise_types),
            "window_cap": int(window_cap),
            "balance_noise_types": True,
        },
        "ber_limit": int(max(bers)) if bers else 40,
        # Don't set ber_exact (mixed training)
        "eval_use_stratified": True,
    }


def parse_eval_per_ber_csv(csv_path: str) -> List[Dict[str, Any]]:
    """Parse eval_per_ber.csv and return list of dicts."""
    results: List[Dict[str, Any]] = []
    try:
        if pd is not None:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                results.append(
                    {
                        "ber": int(row["ber"]),
                        "n": int(row["n"]),
                        "mean": float(row["mean"]),
                        "std": float(row["std"]),
                        "min": float(row["min"]),
                        "max": float(row["max"]),
                    }
                )
        else:
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    results.append(
                        {
                            "ber": int(row["ber"]),
                            "n": int(row["n"]),
                            "mean": float(row["mean"]),
                            "std": float(row["std"]),
                            "min": float(row["min"]),
                            "max": float(row["max"]),
                        }
                    )
    except Exception as e:
        print(f"[WARN] Failed to parse {csv_path}: {e}")
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Run Exp1 AoA + AoO over new GNN encoder variants using mixed-BER training and per-BER eval."
    )
    ap.add_argument("--configs_dir", default=CFG_DIR)
    ap.add_argument("--run_one_path", default=os.path.join(EXP_DIR, "exp1_run.py"))

    # Training params
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_train_windows", type=int, default=256)

    # Mixed-BER curriculum (train)
    ap.add_argument("--train_bers", type=int, nargs="*", default=[10, 20, 30, 40])
    ap.add_argument("--train_noise_types", type=str, nargs="*", default=["uniform", "burst", "mixed"])
    ap.add_argument("--window_cap", type=int, default=256, help="Curriculum window_cap override (default: 256)")

    # Evaluation params
    ap.add_argument("--eval_n_per_ber", type=int, default=10)

    # Repeats
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)

    # AoO superwindow settings
    ap.add_argument("--ao_k", type=int, nargs="*", default=[4])
    ap.add_argument("--ao_stride", type=int, default=None)

    # Skip stages
    ap.add_argument("--skip_aoa", action="store_true")
    ap.add_argument("--skip_aoo", action="store_true")

    # Data dirs
    ap.add_argument("--clean_dir", type=str, default=None)
    ap.add_argument("--noise_dir", type=str, default=None)

    # GPU/perf
    ap.add_argument("--gpu_memory_limit_mb", type=int, default=None)
    ap.add_argument("--use_mixed_precision", action="store_true", default=False)

    # Maintenance
    ap.add_argument(
        "--clean_results",
        action="store_true",
        help="Delete prior run folders for this sweep under results/exp1 before running.",
    )
    ap.add_argument("--no_pause", action="store_true", help="Do not prompt before starting.")

    args = ap.parse_args()

    # Validate base + runner
    base_yaml = os.path.join(args.configs_dir, "base.yaml")
    if not os.path.exists(base_yaml):
        sys.exit(f"[ERROR] base.yaml not found at {base_yaml}")
    if not os.path.exists(args.run_one_path):
        sys.exit(f"[ERROR] exp1_run.py not found at {args.run_one_path}")

    # exp1_run.py features we rely on
    for flag in ["--run_name", "--config_override"]:
        if not exp1_run_supports(flag, args.run_one_path):
            sys.exit(f"[ERROR] exp1_run.py does not support {flag}. Apply the exp1_run.py drop-in first.")
    ao_flags_ok = exp1_run_supports("--ao_k", args.run_one_path) and exp1_run_supports("--ao_stride", args.run_one_path)

    base_cfg = load_yaml_safe(base_yaml)
    out_root = base_cfg.get("paths", {}).get("out_root", os.path.join("results", "exp1"))
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = int(args.ao_stride) if args.ao_stride is not None else base_rf

    # Resolve config paths
    aoa_cfgs = [os.path.join(args.configs_dir, c) for c in NEW_AOA_CONFIGS if os.path.isfile(os.path.join(args.configs_dir, c))]
    aoo_cfgs = [os.path.join(args.configs_dir, c) for c in NEW_AOO_CONFIGS if os.path.isfile(os.path.join(args.configs_dir, c))]

    if not aoa_cfgs and not aoo_cfgs:
        sys.exit("[ERROR] No GNN encoder configs found in configs_dir.")

    # Build common passthrough args to exp1_run.py
    passthrough = [
        "--epochs", str(int(args.epochs)),
        "--batch_size", str(int(args.batch_size)),
        "--max_train_windows", str(int(args.max_train_windows)),
        "--eval_n_per_ber", str(int(args.eval_n_per_ber)),
    ]
    if args.gpu_memory_limit_mb is not None:
        passthrough += ["--gpu_memory_limit_mb", str(int(args.gpu_memory_limit_mb))]
    if args.use_mixed_precision:
        passthrough += ["--use_mixed_precision"]
    if args.clean_dir is not None:
        passthrough += ["--clean_dir", args.clean_dir]
    if args.noise_dir is not None:
        passthrough += ["--noise_dir", args.noise_dir]

    # Mixed-BER override (temp json)
    mixed_override = create_mixed_ber_config_override(
        bers=list(map(int, args.train_bers)),
        noise_types=list(args.train_noise_types),
        window_cap=int(args.window_cap),
    )

    # Count total models
    total_models = 0
    if not args.skip_aoa:
        total_models += len(aoa_cfgs) * int(args.repeats)
    if not args.skip_aoo:
        total_models += len(aoo_cfgs) * int(args.repeats) * (len(args.ao_k) if args.ao_k else 1)

    # Print configuration summary
    print("=" * 80)
    print("GNN ENCODER SWEEP (MIXED-BER TRAINING + PER-BER EVAL)")
    print("=" * 80)
    print(f"AoA configs: {len(aoa_cfgs)}")
    print(f"AoO configs: {len(aoo_cfgs)}")
    print()
    print(f"Train bers: {list(map(int, args.train_bers))}")
    print(f"Train noise types: {list(args.train_noise_types)}")
    print(f"Curriculum window_cap: {int(args.window_cap)}")
    print()
    print(f"Epochs: {int(args.epochs)} | Batch: {int(args.batch_size)} | Max windows: {int(args.max_train_windows)}")
    print(f"Eval n/BER: {int(args.eval_n_per_ber)}")
    print(f"Repeats: {int(args.repeats)} | Base seed: {int(args.seed)}")
    print()
    if not args.skip_aoo:
        print(f"AoO k list: {list(map(int, args.ao_k))} | stride: {int(ao_stride)} (base_rf={base_rf})")
        if not ao_flags_ok:
            print("[WARN] exp1_run.py does not appear to support --ao_k/--ao_stride; AoO runs may fail.")
    print()
    print(f"Total models to train: {total_models}")
    print("=" * 80)
    print()

    if not args.no_pause:
        try:
            input("Press Enter to start training or Ctrl+C to abort... ")
        except KeyboardInterrupt:
            print("\n[ABORTED]")
            return

    # Optionally clean only relevant folders
    if args.clean_results:
        run_names: List[str] = []
        if not args.skip_aoa:
            for cfg_path in aoa_cfgs:
                run_names.append(_label_from_cfg_name(cfg_path))
                if args.repeats > 1:
                    for rep in range(int(args.repeats)):
                        run_names.append(f"{_label_from_cfg_name(cfg_path)}_rep{rep}")
        if not args.skip_aoo:
            for cfg_path in aoo_cfgs:
                base_run = _label_from_cfg_name(cfg_path)
                for k in (args.ao_k or [4]):
                    for rep in range(int(args.repeats)):
                        rep_suffix = "" if int(args.repeats) == 1 else f"_rep{rep}"
                        # We set run_name fully here to avoid collisions:
                        # <base>_swx{k}_s{stride}[ _repN ]
                        run_names.append(f"{base_run}_swx{int(k)}_s{int(ao_stride)}{rep_suffix}")
        _maybe_clean_results(out_root=out_root, run_names=run_names)

    # Track results
    start_time = time.time()
    completed = 0
    all_results: List[Dict[str, Any]] = []
    param_counts: Dict[str, str] = {}

    def train_one(cfg_path: str, run_name: str, seed_val: int, extra_args: Optional[List[str]] = None) -> bool:
        nonlocal completed

        # Write temp override json
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
            json.dump(mixed_override, tf, indent=2)
            override_path = tf.name

        try:
            cmd = [
                sys.executable, args.run_one_path,
                "--config", cfg_path,
                "--config_override", override_path,
                "--seed", str(int(seed_val)),
                "--run_name", run_name,
            ] + passthrough

            if extra_args:
                cmd += list(extra_args)

            print()
            print("=" * 80)
            print(f"[{completed + 1}/{total_models}] Training: {run_name}")
            print("=" * 80)
            print(f"Config: {os.path.basename(cfg_path)}")
            print(f"Seed: {seed_val}")
            if extra_args:
                print(f"Extra: {' '.join(extra_args)}")
            print()

            rc, tail_lines = run_cmd(cmd)
            if rc != 0:
                print(f"[ERROR] Training failed for {run_name} (rc={rc})")
                return False

            # Param count (best-effort)
            pc = extract_param_count(tail_lines)
            if pc:
                param_counts[run_name] = pc

            # Parse eval_per_ber.csv
            model_dir = os.path.join(out_root, run_name)
            eval_per_ber = os.path.join(model_dir, "eval_per_ber.csv")
            if not os.path.exists(eval_per_ber):
                print(f"[WARN] eval_per_ber.csv not found at {eval_per_ber}")
                return False

            ber_results = parse_eval_per_ber_csv(eval_per_ber)

            is_aoo = bool(extra_args and ("--ao_k" in extra_args))
            ao_k_val = None
            ao_stride_val = None
            if is_aoo:
                # Extract the values from extra_args
                try:
                    ao_k_val = int(extra_args[extra_args.index("--ao_k") + 1])
                except Exception:
                    ao_k_val = None
                try:
                    ao_stride_val = int(extra_args[extra_args.index("--ao_stride") + 1])
                except Exception:
                    ao_stride_val = None

            for br in ber_results:
                all_results.append({
                    "variant": run_name,
                    "config": os.path.basename(cfg_path),
                    "seed": int(seed_val),
                    "ber": int(br["ber"]),
                    "n_eval": int(br["n"]),
                    "rmse_mean": float(br["mean"]),
                    "rmse_std": float(br["std"]),
                    "rmse_min": float(br["min"]),
                    "rmse_max": float(br["max"]),
                    "is_aoo": bool(is_aoo),
                    "ao_k": ao_k_val,
                    "ao_stride": ao_stride_val,
                })

            # Print per-run summary
            print()
            print(f"[RESULTS] {run_name}")
            print("-" * 80)
            print(f"{'BER':<6} {'N':<4} {'Mean RMSE':<12} {'Std RMSE':<12} {'Min':<12} {'Max':<12}")
            print("-" * 80)
            for br in ber_results:
                print(f"{br['ber']:<6} {br['n']:<4} {br['mean']:<12.6f} {br['std']:<12.6f} {br['min']:<12.6f} {br['max']:<12.6f}")

            completed += 1

            # ETA
            elapsed = time.time() - start_time
            avg_time = elapsed / max(1, completed)
            remaining = max(0, total_models - completed)
            eta = remaining * avg_time
            print()
            print(f"[PROGRESS] Completed {completed}/{total_models} models")
            print(f"[PROGRESS] Elapsed: {elapsed/60:.1f} min, ETA: {eta/60:.1f} min")

            return True

        finally:
            try:
                os.unlink(override_path)
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # Stage 1: AoA (new GNN encoders) - mixed-BER training ONCE per config
    # -------------------------------------------------------------------------
    if not args.skip_aoa:
        print("\n=== Stage 1: AoA (new GNN encoders, mixed-BER train) ===\n")
        for cfg_path in aoa_cfgs:
            base = _label_from_cfg_name(cfg_path)
            for rep in range(int(args.repeats)):
                seed_val = int(args.seed) + rep
                run_name = base if int(args.repeats) == 1 else f"{base}_rep{rep}"
                train_one(cfg_path, run_name, seed_val, extra_args=None)
    else:
        print("\n[INFO] Skipping AoA stage as requested.\n")

    # -------------------------------------------------------------------------
    # Stage 2: AoO (superwindow) - mixed-BER training ONCE per config per k
    # -------------------------------------------------------------------------
    if not args.skip_aoo:
        print("\n=== Stage 2: AoO (superwindow, mixed-BER train) ===\n")
        if not ao_flags_ok:
            print("[ERROR] exp1_run.py does not appear to support --ao_k/--ao_stride; cannot run AoO stage.")
            sys.exit(2)

        k_list = list(args.ao_k) if args.ao_k else [4]
        for cfg_path in aoo_cfgs:
            base = _label_from_cfg_name(cfg_path)  # e.g. gnn_w8_sw
            for k in k_list:
                for rep in range(int(args.repeats)):
                    seed_val = int(args.seed) + rep
                    rep_suffix = "" if int(args.repeats) == 1 else f"_rep{rep}"
                    # Make run_name include k/stride to avoid collisions and mirror harness semantics
                    run_name = f"{base}_swx{int(k)}_s{int(ao_stride)}{rep_suffix}"
                    extra_args = ["--ao_k", str(int(k)), "--ao_stride", str(int(ao_stride))]
                    train_one(cfg_path, run_name, seed_val, extra_args=extra_args)
    else:
        print("\n[INFO] Skipping AoO stage as requested.\n")

    # -------------------------------------------------------------------------
    # Summary + save aggregated results
    # -------------------------------------------------------------------------
    total_time = time.time() - start_time
    print()
    print("=" * 80)
    print("SWEEP COMPLETE")
    print("=" * 80)
    print(f"Completed: {completed}/{total_models} models")
    if completed > 0:
        print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
        print(f"Average per model: {total_time/completed/60:.1f} minutes")
    print()

    if param_counts:
        print("=" * 80)
        print("MODEL PARAMETER COUNTS (best-effort)")
        print("=" * 80)
        for rn, pc in sorted(param_counts.items()):
            print(f"{rn:<45} {pc:>15} params")
        print()

    if not all_results:
        print("[WARN] No eval_per_ber results collected. Check exp1_run.py output for eval_per_ber.csv generation.")
        return

    os.makedirs(out_root, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Detailed results CSV
    results_csv = os.path.join(out_root, f"gnnenc_mixed_ber_results_{ts}.csv")
    fieldnames = [
        "variant", "config", "seed", "ber", "n_eval",
        "rmse_mean", "rmse_std", "rmse_min", "rmse_max",
        "is_aoo", "ao_k", "ao_stride",
    ]
    with open(results_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in sorted(all_results, key=lambda x: (x["variant"], x["ber"])):
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[SAVED] {results_csv}")

    # Aggregated across repeats (mean over repeats of rmse_mean), per (base_variant, ber)
    if int(args.repeats) > 1:
        groups = defaultdict(list)
        for r in all_results:
            # Group by stripping _repN if present
            base_variant = re.sub(r"_rep\d+$", "", r["variant"])
            key = (base_variant, int(r["ber"]), bool(r["is_aoo"]), r.get("ao_k"), r.get("ao_stride"))
            groups[key].append(float(r["rmse_mean"]))

        agg_rows = []
        for (variant, ber, is_aoo, k, stride), vals in groups.items():
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
            agg_rows.append({
                "variant": variant,
                "ber": ber,
                "is_aoo": is_aoo,
                "ao_k": k,
                "ao_stride": stride,
                "n_repeats": len(vals),
                "mean_rmse": mean,
                "std_rmse": math.sqrt(var),
                "min_rmse": min(vals),
                "max_rmse": max(vals),
            })

        agg_csv = os.path.join(out_root, f"gnnenc_mixed_ber_aggregated_{ts}.csv")
        agg_fields = [
            "variant", "ber", "is_aoo", "ao_k", "ao_stride", "n_repeats",
            "mean_rmse", "std_rmse", "min_rmse", "max_rmse",
        ]
        with open(agg_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=agg_fields)
            w.writeheader()
            for r in sorted(agg_rows, key=lambda x: (x["variant"], x["ber"])):
                w.writerow({k: r.get(k, "") for k in agg_fields})
        print(f"[SAVED] {agg_csv}")
    else:
        agg_csv = None

    # Pretty summary to console (variant -> per BER)
    print()
    print("=" * 80)
    print("PERFORMANCE SUMMARY (per run)")
    print("=" * 80)

    by_variant = defaultdict(list)
    for r in all_results:
        by_variant[r["variant"]].append(r)

    for variant in sorted(by_variant.keys()):
        rows = sorted(by_variant[variant], key=lambda x: x["ber"])
        print(f"\n{variant}:")
        print("-" * 80)
        print(f"{'BER':<6} {'N':<4} {'Mean RMSE':<12} {'Std RMSE':<12}")
        print("-" * 80)
        for r in rows:
            print(f"{int(r['ber']):<6} {int(r['n_eval']):<4} {float(r['rmse_mean']):<12.6f} {float(r['rmse_std']):<12.6f}")

    print()
    print("=" * 80)
    print("Results saved to:")
    print(f"  - {results_csv}")
    if agg_csv:
        print(f"  - {agg_csv}")
    print(f"  - Individual model results: {out_root}/*/eval_per_ber.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
