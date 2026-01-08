#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py

Convenience runner for Experiment 1 apples-to-apples (AoA) and apples-to-oranges (AoO)
comparisons across multiple exact BER levels and repeated trials.

NEW: Programmatic ablation support - configure model variants without creating new YAMLs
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


# ============================================================================
# ABLATION CONFIGURATIONS (Edit these to define your experiments)
# ============================================================================

# Example: GNN encoder architecture ablations
GNN_ENCODER_ABLATIONS = [
    {
        "variant_name": "gnn_gcn_4layer",
        "model_type": "gnn",
        "encoder": {
            "gnn_type": "gcn",
            "num_layers": 4,
            "hidden_dim": 64,
        }
    },
    {
        "variant_name": "gnn_gat_4layer",
        "model_type": "gnn",
        "encoder": {
            "gnn_type": "gat",
            "num_layers": 4,
            "hidden_dim": 64,
            "num_heads": 4,
        }
    },
    {
        "variant_name": "gnn_gin_4layer",
        "model_type": "gnn",
        "encoder": {
            "gnn_type": "gin",
            "num_layers": 4,
            "hidden_dim": 64,
        }
    },
    {
        "variant_name": "gnn_gcn_8layer",
        "model_type": "gnn",
        "encoder": {
            "gnn_type": "gcn",
            "num_layers": 8,
            "hidden_dim": 64,
        }
    },
]

# Example: Loss function ablations
LOSS_ABLATIONS = [
    {
        "variant_name": "cnn_bce",
        "model_type": "cnn",
        "loss": {
            "recon_type": "bce"
        }
    },
    {
        "variant_name": "cnn_mse",
        "model_type": "cnn",
        "loss": {
            "recon_type": "mse"
        }
    },
    {
        "variant_name": "cnn_soft_value",
        "model_type": "cnn",
        "loss": {
            "recon_type": "bce_soft_value",
            "soft_value_lambda": 0.5,
            "soft_value_scale": 90.0,
        }
    },
    {
        "variant_name": "cnn_huber",
        "model_type": "cnn",
        "loss": {
            "recon_type": "huber",
            "huber_delta": 1.0,
        }
    },
]

# Example: CNN depth ablations
CNN_DEPTH_ABLATIONS = [
    {
        "variant_name": "cnn_shallow",
        "model_type": "cnn",
        "encoder": {
            "num_conv_layers": 2,
            "filters": [32, 64],
        }
    },
    {
        "variant_name": "cnn_medium",
        "model_type": "cnn",
        "encoder": {
            "num_conv_layers": 4,
            "filters": [32, 64, 128, 256],
        }
    },
    {
        "variant_name": "cnn_deep",
        "model_type": "cnn",
        "encoder": {
            "num_conv_layers": 6,
            "filters": [32, 64, 128, 256, 512, 512],
        }
    },
]

# Example: Latent dimension ablations
LATENT_DIM_ABLATIONS = [
    {
        "variant_name": "cnn_latent8",
        "model_type": "cnn",
        "latent_dim": 8,
    },
    {
        "variant_name": "cnn_latent16",
        "model_type": "cnn",
        "latent_dim": 16,
    },
    {
        "variant_name": "cnn_latent32",
        "model_type": "cnn",
        "latent_dim": 32,
    },
    {
        "variant_name": "cnn_latent64",
        "model_type": "cnn",
        "latent_dim": 64,
    },
]

# Map ablation mode names to config sets
ABLATION_MODES = {
    "gnn_encoder": GNN_ENCODER_ABLATIONS,
    "loss": LOSS_ABLATIONS,
    "cnn_depth": CNN_DEPTH_ABLATIONS,
    "latent_dim": LATENT_DIM_ABLATIONS,
}


# ============================================================================
# Helper Functions
# ============================================================================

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
            if len(tail_lines) > 80:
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


def exp1_run_supports_config_override(run_one_path):
    """Check if exp1_run.py supports --config_override flag."""
    try:
        with open(run_one_path, "r", encoding="utf-8") as f:
            txt = f.read()
        return "--config_override" in txt
    except Exception:
        return False


def extract_param_count(tail_lines):
    """Extract total parameter count from exp1_run.py output."""
    for line in reversed(tail_lines):
        if "Total params:" in line or "total params:" in line.lower():
            match = re.search(r"(?:Total|total)\s+params?:?\s*([\d,]+)", line, re.IGNORECASE)
            if match:
                return match.group(1)
    return None


def _parse_ts(ts_val: str):
    """
    Best-effort timestamp parse.
    Supports:
      - "YYYY-mm-dd HH:MM:SS"
      - "YYYY-mm-ddTHH:MM:SS"
      - ISO strings with fractional seconds
    Returns datetime or None.
    """
    if not ts_val:
        return None
    s = str(ts_val).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt)
        except Exception:
            pass
    # Last resort: try fromisoformat
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def harvest_eval_csvs(out_root, t0_dt=None):
    """
    Find '**/eval.csv' under out_root, harvest rows (optionally filter by timestamp >= t0_dt),
    and enrich with mode (AoA/AoO), ao_k/ao_stride, ber, rmse, and out_dir.
    """
    rows = []
    pattern = os.path.join(out_root, "**", "eval.csv")

    for eval_path in glob.glob(pattern, recursive=True):
        variant_dir = os.path.dirname(eval_path)
        variant_name = os.path.basename(variant_dir)

        # Default heuristic (can be overridden by row fields)
        mode = "AoO" if ("_swx" in variant_name or "_aoo" in variant_name.lower()) else "AoA"

        # Regex fallback from name
        ao_k = None
        ao_stride = None
        m = re.search(r"_swx(\d+)_s(\d+)", variant_name)
        if m:
            ao_k = int(m.group(1))
            ao_stride = int(m.group(2))

        def _add_row(rec):
            ts_val = rec.get("timestamp", rec.get("time", ""))  # writer-dependent
            ts_dt = _parse_ts(ts_val)

            if t0_dt is not None and ts_dt is not None and ts_dt < t0_dt:
                return

            # BER extraction preference order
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

            # RMSE key can be rmse or rmse_single depending on writer
            rmse_raw = rec.get("rmse", rec.get("rmse_single", None))
            try:
                rmse_val = float(rmse_raw) if rmse_raw not in (None, "",) else None
            except Exception:
                rmse_val = None

            # If exp1_run writes these, prefer row metadata over name heuristics
            row_ao_k = rec.get("ao_k", None)
            row_ao_stride = rec.get("ao_stride", None)
            row_mode = rec.get("mode", None)

            _ao_k = ao_k
            _ao_stride = ao_stride
            _mode = mode

            try:
                if row_ao_k not in (None, "",):
                    _ao_k = int(float(row_ao_k))
                    _mode = "AoO"
                if row_ao_stride not in (None, "",):
                    _ao_stride = int(float(row_ao_stride))
                    _mode = "AoO"
            except Exception:
                pass

            if row_mode:
                _mode = str(row_mode)

            rows.append({
                "timestamp": str(ts_val),
                "variant": variant_name,
                "model_type": rec.get("model_type", ""),
                "receptive_field": rec.get("receptive_field", rec.get("rf", "")),
                "ber": ber_val,
                "rmse": rmse_val,
                "mode": _mode,
                "ao_k": _ao_k,
                "ao_stride": _ao_stride,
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
                    _add_row(r.to_dict() if hasattr(r, "to_dict") else dict(r))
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
            r.get("mode", ""),
            r.get("variant", ""),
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
            f"{str(r.get('mode','')):<4}  {str(r.get('variant','')):<28} {rf_str:>4}  "
            f"{str(r.get('ao_k') or '-'):>3}  {str(r.get('ao_stride') or '-'):>6}  "
            f"{(str(r.get('ber')) if r.get('ber') is not None else '-'):>4}  "
            f"{rmse_str:>10}  {r.get('out_dir','')}"
        )


def main():
    ap = argparse.ArgumentParser(description="Run AoA + AoO comparisons and collect results.")
    ap.add_argument("--configs_dir", default=CFG_DIR, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--run_one_path", default=os.path.join(EXP_DIR, "exp1_run.py"),
                    help="Path to exp1_run.py")

    # NEW: Ablation mode selection
    ap.add_argument("--ablation_mode", type=str, default=None,
                    choices=list(ABLATION_MODES.keys()) + ["none"],
                    help="Programmatic ablation mode (overrides --configs if set)")
    ap.add_argument("--base_config", type=str, default="base.yaml",
                    help="Base config YAML to use with ablation mode (default: base.yaml)")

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
                    help="Base seed; each repeat uses base+rep (rep starts at 0)")

    # Skips
    ap.add_argument("--skip_aoa", action="store_true", help="Skip apples-to-apples stage")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip apples-to-oranges stage")

    # Optional explicit data dirs (forwarded)
    ap.add_argument("--clean_dir", type=str, default=None)
    ap.add_argument("--noise_dir", type=str, default=None)

    args = ap.parse_args()

    # Validate exp1_run.py supports required features
    if args.ablation_mode and args.ablation_mode != "none":
        if not exp1_run_supports_config_override(args.run_one_path):
            sys.exit(f"[ERROR] {args.run_one_path} does not support --config_override flag.\n"
                     "Please update exp1_run.py first (see instructions).")

    base_yaml = os.path.join(args.configs_dir, "base.yaml")
    if not os.path.exists(base_yaml):
        sys.exit(f"[ERROR] base.yaml not found at {base_yaml}")

    base_cfg = load_yaml_safe(base_yaml)
    out_root = base_cfg.get("paths", {}).get("out_root", os.path.join("results", "exp1"))
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = args.ao_stride if args.ao_stride is not None else base_rf

    # Determine which configs to run
    if args.ablation_mode and args.ablation_mode != "none":
        print(f"\n[INFO] Using programmatic ablation mode: {args.ablation_mode}")
        ablation_configs = ABLATION_MODES[args.ablation_mode]
        base_config_path = os.path.join(args.configs_dir, args.base_config)
        
        if not os.path.exists(base_config_path):
            sys.exit(f"[ERROR] Base config not found: {base_config_path}")
        
        print(f"[INFO] Base config: {base_config_path}")
        print(f"[INFO] Running {len(ablation_configs)} ablation variants")
    else:
        print(f"\n[INFO] Using traditional config file mode")
        ablation_configs = None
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

    # Timestamp filter: keep only rows written after script starts
    t0_dt = datetime.now()

    # Track parameter counts to verify different models
    param_counts = {}

    # -----------------------------
    # Stage 1: Apples-to-Apples
    # -----------------------------
    if not args.skip_aoa:
        print("\n=== Stage 1: Apples-to-Apples (AoA) ===")
        
        if ablation_configs is not None:
            # Programmatic ablation mode
            for abl_orig in ablation_configs:
                # Deep copy to avoid modifying the original
                abl = dict(abl_orig)
                variant_name = abl.pop("variant_name")
                
                for ber in args.bers:
                    for rep in range(int(args.repeats)):
                        seed_val = int(args.seed) + rep
                        run_name = f"{variant_name}_ber{ber}_rep{rep}"
                        
                        # Create temporary JSON override file
                        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tf:
                            json.dump(abl, tf, indent=2)
                            override_path = tf.name
                        
                        try:
                            cmd = [
                                sys.executable, args.run_one_path,
                                "--config", base_config_path,
                                "--config_override", override_path,
                                "--ber_exact", str(int(ber)),
                                "--seed", str(seed_val),
                                "--run_name", run_name,
                            ] + passthrough
                            
                            rc, tail = run_cmd(cmd)
                            
                            # Extract and log parameter count
                            param_count = extract_param_count(tail)
                            if param_count:
                                param_counts[variant_name] = param_count
                                print(f"  → Model '{variant_name}' has {param_count} parameters")
                            
                            if rc != 0:
                                print(f"[WARN] Ablation '{variant_name}' failed (BER={ber}, rep={rep})")
                        finally:
                            # Clean up temp file
                            try:
                                os.unlink(override_path)
                            except Exception:
                                pass
        else:
            # Traditional config file mode
            for ber in args.bers:
                for rep in range(int(args.repeats)):
                    seed_val = int(args.seed) + rep
                    for cfg in cfg_paths:
                        cmd = [
                            sys.executable, args.run_one_path,
                            "--config", cfg,
                            "--ber_exact", str(int(ber)),
                            "--seed", str(seed_val),
                        ] + passthrough
                        rc, tail = run_cmd(cmd)
                        
                        # Extract and log parameter count
                        variant = os.path.basename(cfg).replace(".yaml", "").replace("exp1_", "")
                        param_count = extract_param_count(tail)
                        if param_count:
                            param_counts[variant] = param_count
                            print(f"  → Model '{variant}' has {param_count} parameters")
                        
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
            if ablation_configs is not None:
                # Filter to attention variants only
                attn_ablations = [a for a in ablation_configs if "attn" in a.get("variant_name", "").lower()]
                if not attn_ablations:
                    print("[INFO] No attention variants in current ablation mode; skipping AoO.")
                else:
                    for abl_orig in attn_ablations:
                        abl = dict(abl_orig)
                        variant_name = abl.pop("variant_name")
                        
                        for k in args.ao_k:
                            for ber in args.bers:
                                for rep in range(int(args.repeats)):
                                    seed_val = int(args.seed) + rep
                                    run_name = f"{variant_name}_swx{k}_s{ao_stride}_ber{ber}_rep{rep}"
                                    
                                    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tf:
                                        json.dump(abl, tf, indent=2)
                                        override_path = tf.name
                                    
                                    try:
                                        cmd = [
                                            sys.executable, args.run_one_path,
                                            "--config", base_config_path,
                                            "--config_override", override_path,
                                            "--ao_k", str(int(k)),
                                            "--ao_stride", str(int(ao_stride)),
                                            "--ber_exact", str(int(ber)),
                                            "--seed", str(seed_val),
                                            "--run_name", run_name,
                                        ] + passthrough
                                        
                                        rc, tail = run_cmd(cmd)
                                        
                                        param_count = extract_param_count(tail)
                                        if param_count:
                                            param_counts[f"{variant_name}_aoo"] = param_count
                                            print(f"  → Model '{variant_name}' (AoO) has {param_count} parameters")
                                        
                                        if rc != 0:
                                            print(f"[WARN] AoO ablation '{variant_name}' failed (k={k}, stride={ao_stride}, BER={ber}, rep={rep})")
                                    finally:
                                        try:
                                            os.unlink(override_path)
                                        except Exception:
                                            pass
            else:
                # Traditional mode
                for cfg in attn_cfg_paths:
                    for k in args.ao_k:
                        for ber in args.bers:
                            for rep in range(int(args.repeats)):
                                seed_val = int(args.seed) + rep
                                cmd = [
                                    sys.executable, args.run_one_path,
                                    "--config", cfg,
                                    "--ao_k", str(int(k)),
                                    "--ao_stride", str(int(ao_stride)),
                                    "--ber_exact", str(int(ber)),
                                    "--seed", str(seed_val),
                                ] + passthrough
                                rc, tail = run_cmd(cmd)
                                
                                variant = os.path.basename(cfg).replace(".yaml", "").replace("exp1_", "")
                                param_count = extract_param_count(tail)
                                if param_count:
                                    param_counts[f"{variant}_aoo"] = param_count
                                    print(f"  → Model '{variant}' (AoO) has {param_count} parameters")
                                
                                if rc != 0:
                                    print(f"[WARN] AoO run failed for {cfg} (k={k}, stride={ao_stride}, BER={ber}, rep={rep})")
        else:
            print("[WARN] exp1_run.py does not appear to support --ao_k / --ao_stride; skipping AoO stage.")
    else:
        print("\n[INFO] Skipping AoO stage as requested.")

    # -----------------------------
    # Parameter Count Summary
    # -----------------------------
    if param_counts:
        print("\n=== Model Parameter Counts ===")
        for variant, count in sorted(param_counts.items()):
            print(f"{variant:<40} {count:>15} parameters")
        
        # Check for duplicates (warning sign!)
        unique_counts = set(param_counts.values())
        if len(unique_counts) < len(param_counts):
            print("\n⚠️  [WARN] Multiple variants have identical parameter counts!")
            print("    This may indicate the same model is being run multiple times.")
            from collections import Counter
            count_freq = Counter(param_counts.values())
            for count, freq in count_freq.items():
                if freq > 1:
                    dupes = [v for v, c in param_counts.items() if c == count]
                    print(f"    {count} parameters: {', '.join(dupes)}")

    # -----------------------------
    # Harvest + Save Summary
    # -----------------------------
    print("\n=== Harvesting results ===")
    rows = harvest_eval_csvs(out_root=out_root, t0_dt=t0_dt)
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