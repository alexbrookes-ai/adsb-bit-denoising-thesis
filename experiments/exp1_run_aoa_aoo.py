#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py

Trains one model per config on MIXED BER data (stratified sampling across BER 10-40).
Evaluates each model on each BER level separately to measure performance degradation.

Usage:
  python experiments/exp1_run_aoa_aoo.py [--repeats N] [--epochs E] [--eval_n_per_ber N]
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
from collections import defaultdict, Counter

try:
    import pandas as pd
except Exception:
    pd = None

# Paths
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")

# Model configs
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
    """Run subprocess, streaming output; return (rc, stdout_lines)."""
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
    lines = []
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line.rstrip("\n"))
    finally:
        proc.wait()
    return proc.returncode, lines


def extract_param_count(lines):
    """Extract total parameter count from output."""
    for line in reversed(lines):
        if "Total params:" in line or "total params:" in line.lower():
            match = re.search(r"(?:Total|total)\s+params?:?\s*([\d,]+)", line, re.IGNORECASE)
            if match:
                return match.group(1)
    return None


def create_mixed_ber_config_override(bers=[10, 20, 30, 40], noise_types=['uniform', 'burst', 'mixed']):
    """
    Create config override to enable mixed BER training with noise type cycling.
    
    Args:
        bers: BER levels to cycle through
        noise_types: Noise types to cycle through (uniform, burst, mixed)
    
    Returns dict that will be written to temp JSON file.
    """
    return {
        "train_curriculum": {
            "enabled": True,
            "per_epoch": True,  # Cycle through BERs each epoch
            "bers": bers,
            "noise_types": noise_types,  # NEW: Also cycle through noise types
            "window_cap": 256,
            "balance_noise_types": True,  # NEW: Ensure equal representation
        },
        "ber_limit": max(bers),  # Max BER to consider
        # Don't set ber_exact - we want mixed training
        "eval_use_stratified": True,  # Evaluate on all BER levels
    }


def parse_eval_per_ber_csv(csv_path):
    """Parse eval_per_ber.csv and return list of dicts."""
    results = []
    try:
        if pd is not None:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                results.append({
                    'ber': int(row['ber']),
                    'n': int(row['n']),
                    'mean': float(row['mean']),
                    'std': float(row['std']),
                    'min': float(row['min']),
                    'max': float(row['max']),
                })
        else:
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    results.append({
                        'ber': int(row['ber']),
                        'n': int(row['n']),
                        'mean': float(row['mean']),
                        'std': float(row['std']),
                        'min': float(row['min']),
                        'max': float(row['max']),
                    })
    except Exception as e:
        print(f"[WARN] Failed to parse {csv_path}: {e}")
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Train models on mixed BER data and evaluate on each BER level separately."
    )
    ap.add_argument("--configs_dir", default=CFG_DIR, 
                    help="Configs directory (default: experiments/configs)")
    ap.add_argument("--run_one_path", default=os.path.join(EXP_DIR, "exp1_run.py"),
                    help="Path to exp1_run.py")
    
    # Training params
    ap.add_argument("--epochs", type=int, default=30,
                    help="Training epochs (default: 30)")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="Batch size (default: 32)")
    ap.add_argument("--max_train_windows", type=int, default=256,
                    help="Max training windows (default: 256)")
    
    # BER levels to train on
    ap.add_argument("--train_bers", type=int, nargs="*", default=[10, 20, 30, 40],
                    help="BER levels to include in training (default: 10 20 30 40)")
    
    # Noise types to train on
    ap.add_argument("--train_noise_types", type=str, nargs="*", default=['uniform', 'burst', 'mixed'],
                    help="Noise types to cycle through (default: uniform burst mixed)")
    
    # Evaluation params
    ap.add_argument("--eval_n_per_ber", type=int, default=10,
                    help="Evaluation files per BER level (default: 10)")
    
    # Repeats for statistical confidence
    ap.add_argument("--repeats", type=int, default=1,
                    help="Number of independent runs per model (default: 1)")
    ap.add_argument("--seed", type=int, default=1337,
                    help="Base random seed (default: 1337)")
    
    # AoO settings
    ap.add_argument("--ao_k", type=int, default=4,
                    help="Superwindow count for AoO (default: 4)")
    ap.add_argument("--ao_stride", type=int, default=None,
                    help="Superwindow stride for AoO (default: receptive_field from base.yaml)")
    
    # Skip stages
    ap.add_argument("--skip_aoa", action="store_true",
                    help="Skip apples-to-apples models")
    ap.add_argument("--skip_aoo", action="store_true",
                    help="Skip apples-to-oranges models")
    
    # Data directories
    ap.add_argument("--clean_dir", type=str, default=None,
                    help="Override clean data directory")
    ap.add_argument("--noise_dir", type=str, default=None,
                    help="Override noise data directory")
    
    # GPU/performance
    ap.add_argument("--gpu_memory_limit_mb", type=int, default=None,
                    help="GPU memory limit in MB")
    ap.add_argument("--use_mixed_precision", action="store_true",
                    help="Enable mixed precision training")
    
    args = ap.parse_args()
    
    # Validate
    if not os.path.exists(os.path.join(args.configs_dir, "base.yaml")):
        sys.exit(f"[ERROR] base.yaml not found in {args.configs_dir}")
    
    if not os.path.exists(args.run_one_path):
        sys.exit(f"[ERROR] exp1_run.py not found at {args.run_one_path}")
    
    base_cfg = load_yaml_safe(os.path.join(args.configs_dir, "base.yaml"))
    out_root = base_cfg.get("paths", {}).get("out_root", os.path.join("results", "exp1"))
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = args.ao_stride if args.ao_stride is not None else base_rf
    
    # Configuration summary
    print("=" * 80)
    print("MIXED BER TRAINING - EXPERIMENT CONFIGURATION")
    print("=" * 80)
    print(f"Training BER levels: {args.train_bers}")
    print(f"Training noise types: {args.train_noise_types}")
    print(f"Training epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Max train windows: {args.max_train_windows}")
    print(f"Evaluation files per BER: {args.eval_n_per_ber}")
    print(f"Independent repeats: {args.repeats}")
    print(f"Base seed: {args.seed}")
    print()
    print("Training strategy: Curriculum (cycle through BER levels AND noise types)")
    print(f"  Each epoch loads: BER ∈ {args.train_bers}, noise ∈ {args.train_noise_types}")
    print("Evaluation strategy: Stratified sampling (separate metrics per BER)")
    print()
    
    # Count total models
    total_models = 0
    if not args.skip_aoa:
        total_models += len(DEFAULT_CONFIGS) * args.repeats
    if not args.skip_aoo:
        total_models += len(ATTN_CONFIGS) * args.repeats
    
    print(f"Total models to train: {total_models}")
    est_time_min = total_models * 35  # ~35 min per model
    est_time_max = total_models * 55  # ~55 min per model
    print(f"Estimated time: {est_time_min//60}-{est_time_max//60} hours")
    print("=" * 80)
    print()
    
    input("Press Enter to start training or Ctrl+C to abort...")
    
    # Create config override for mixed BER training
    mixed_ber_override = create_mixed_ber_config_override(args.train_bers, args.train_noise_types)
    
    # Common passthrough args
    passthrough = [
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--max_train_windows", str(args.max_train_windows),
        "--eval_n_per_ber", str(args.eval_n_per_ber),
    ]
    
    if args.gpu_memory_limit_mb is not None:
        passthrough += ["--gpu_memory_limit_mb", str(args.gpu_memory_limit_mb)]
    if args.use_mixed_precision:
        passthrough += ["--use_mixed_precision"]
    if args.clean_dir is not None:
        passthrough += ["--clean_dir", args.clean_dir]
    if args.noise_dir is not None:
        passthrough += ["--noise_dir", args.noise_dir]
    
    # Track results
    start_time = time.time()
    completed = 0
    all_results = []
    param_counts = {}
    
    def train_model(config_name, run_name, seed_val, extra_args=None):
        """Train one model and collect results."""
        nonlocal completed
        
        config_path = os.path.join(args.configs_dir, config_name)
        
        print()
        print("=" * 80)
        print(f"[{completed+1}/{total_models}] Training: {run_name}")
        print("=" * 80)
        print(f"Config: {config_name}")
        print(f"Seed: {seed_val}")
        print(f"Output: results/exp1/{run_name}")
        print()
        
        # Create temporary config override
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tf:
            json.dump(mixed_ber_override, tf, indent=2)
            override_path = tf.name
        
        try:
            cmd = [
                sys.executable, args.run_one_path,
                "--config", config_path,
                "--config_override", override_path,
                "--seed", str(seed_val),
                "--run_name", run_name,
            ] + passthrough
            
            if extra_args:
                cmd += extra_args
            
            rc, lines = run_cmd(cmd)
            
            if rc != 0:
                print(f"[ERROR] Training failed for {run_name}")
                return None
            
            # Extract parameter count
            param_count = extract_param_count(lines)
            if param_count:
                base_variant = config_name.replace("exp1_", "").replace(".yaml", "")
                if extra_args and "--ao_k" in extra_args:
                    base_variant += "_aoo"
                param_counts[base_variant] = param_count
                print(f"\n[INFO] Model '{base_variant}' has {param_count} parameters")
            
            # Parse results
            model_dir = os.path.join(out_root, run_name)
            eval_per_ber = os.path.join(model_dir, "eval_per_ber.csv")
            
            if not os.path.exists(eval_per_ber):
                print(f"[WARN] eval_per_ber.csv not found at {eval_per_ber}")
                return None
            
            ber_results = parse_eval_per_ber_csv(eval_per_ber)
            
            # Collect results
            for ber_result in ber_results:
                all_results.append({
                    'variant': run_name,
                    'config': config_name,
                    'seed': seed_val,
                    'ber': ber_result['ber'],
                    'n_eval': ber_result['n'],
                    'rmse_mean': ber_result['mean'],
                    'rmse_std': ber_result['std'],
                    'rmse_min': ber_result['min'],
                    'rmse_max': ber_result['max'],
                    'is_aoo': extra_args is not None and "--ao_k" in extra_args,
                })
            
            # Print summary
            print()
            print(f"[RESULTS] {run_name}")
            print("-" * 80)
            print(f"{'BER':<6} {'N':<4} {'Mean RMSE':<12} {'Std RMSE':<12} {'Min':<12} {'Max':<12}")
            print("-" * 80)
            for br in ber_results:
                print(f"{br['ber']:<6} {br['n']:<4} {br['mean']:<12.6f} {br['std']:<12.6f} "
                      f"{br['min']:<12.6f} {br['max']:<12.6f}")
            print()
            
            completed += 1
            
            # Time estimate
            elapsed = time.time() - start_time
            avg_time = elapsed / completed
            remaining = total_models - completed
            eta = remaining * avg_time
            
            print(f"[PROGRESS] Completed {completed}/{total_models} models")
            print(f"[PROGRESS] Elapsed: {elapsed/60:.1f} min, ETA: {eta/60:.1f} min")
            
        finally:
            try:
                os.unlink(override_path)
            except:
                pass
    
    # -------------------------------------------------------------------------
    # Stage 1: Apples-to-Apples (AoA)
    # -------------------------------------------------------------------------
    if not args.skip_aoa:
        print()
        print("=" * 80)
        print("STAGE 1: APPLES-TO-APPLES (AoA)")
        print("=" * 80)
        print()
        
        for config_name in DEFAULT_CONFIGS:
            base_name = config_name.replace("exp1_", "").replace(".yaml", "")
            
            for rep in range(args.repeats):
                seed_val = args.seed + rep
                
                if args.repeats == 1:
                    run_name = base_name
                else:
                    run_name = f"{base_name}_rep{rep}"
                
                train_model(config_name, run_name, seed_val)
    
    # -------------------------------------------------------------------------
    # Stage 2: Apples-to-Oranges (AoO)
    # -------------------------------------------------------------------------
    if not args.skip_aoo:
        print()
        print("=" * 80)
        print("STAGE 2: APPLES-TO-ORANGES (AoO)")
        print("=" * 80)
        print()
        
        for config_name in ATTN_CONFIGS:
            base_name = config_name.replace("exp1_", "").replace(".yaml", "")
            
            for rep in range(args.repeats):
                seed_val = args.seed + rep
                
                if args.repeats == 1:
                    run_name = f"{base_name}_aoo"
                else:
                    run_name = f"{base_name}_aoo_rep{rep}"
                
                extra_args = ["--ao_k", str(args.ao_k), "--ao_stride", str(ao_stride)]
                train_model(config_name, run_name, seed_val, extra_args)
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    total_time = time.time() - start_time
    
    print()
    print("=" * 80)
    print("ALL TRAINING COMPLETE!")
    print("=" * 80)
    print()
    print(f"Completed: {completed}/{total_models} models")
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    print(f"Average per model: {total_time/completed/60:.1f} minutes")
    print()
    
    # Parameter counts
    if param_counts:
        print("=" * 80)
        print("MODEL PARAMETER COUNTS")
        print("=" * 80)
        for variant, count in sorted(param_counts.items()):
            print(f"{variant:<30} {count:>15} parameters")
        print()
    
    # Save aggregated results
    if all_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Detailed results CSV
        results_csv = os.path.join(out_root, f"mixed_ber_results_{timestamp}.csv")
        fieldnames = ['variant', 'config', 'seed', 'ber', 'n_eval', 
                     'rmse_mean', 'rmse_std', 'rmse_min', 'rmse_max', 'is_aoo']
        
        with open(results_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in sorted(all_results, key=lambda x: (x['variant'], x['ber'])):
                writer.writerow(r)
        
        print(f"[SAVED] {results_csv}")
        
        # Aggregated statistics (if multiple repeats)
        if args.repeats > 1:
            # Group by (base_variant, ber)
            groups = defaultdict(list)
            for r in all_results:
                # Strip _repN suffix for grouping
                base_variant = re.sub(r'_rep\d+$', '', r['variant'])
                key = (base_variant, r['ber'], r['is_aoo'])
                groups[key].append(r['rmse_mean'])
            
            agg_results = []
            for (variant, ber, is_aoo), means in groups.items():
                agg_results.append({
                    'variant': variant,
                    'ber': ber,
                    'is_aoo': is_aoo,
                    'n_repeats': len(means),
                    'mean_rmse': sum(means) / len(means),
                    'std_rmse': math.sqrt(sum((x - sum(means)/len(means))**2 for x in means) / (len(means)-1)) if len(means) > 1 else 0,
                    'min_rmse': min(means),
                    'max_rmse': max(means),
                })
            
            agg_csv = os.path.join(out_root, f"mixed_ber_aggregated_{timestamp}.csv")
            agg_fieldnames = ['variant', 'ber', 'is_aoo', 'n_repeats', 
                             'mean_rmse', 'std_rmse', 'min_rmse', 'max_rmse']
            
            with open(agg_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=agg_fieldnames)
                writer.writeheader()
                for r in sorted(agg_results, key=lambda x: (x['variant'], x['ber'])):
                    writer.writerow(r)
            
            print(f"[SAVED] {agg_csv}")
        
        # Summary table
        print()
        print("=" * 80)
        print("PERFORMANCE SUMMARY")
        print("=" * 80)
        print()
        
        # Group by variant
        by_variant = defaultdict(list)
        for r in all_results:
            by_variant[r['variant']].append(r)
        
        for variant in sorted(by_variant.keys()):
            results = sorted(by_variant[variant], key=lambda x: x['ber'])
            print(f"\n{variant}:")
            print("-" * 80)
            print(f"{'BER':<6} {'N':<4} {'Mean RMSE':<12} {'Std RMSE':<12}")
            print("-" * 80)
            for r in results:
                print(f"{r['ber']:<6} {r['n_eval']:<4} {r['rmse_mean']:<12.6f} {r['rmse_std']:<12.6f}")
        
        print()
        print("=" * 80)
        print("Results saved to:")
        print(f"  - {results_csv}")
        if args.repeats > 1:
            print(f"  - {agg_csv}")
        print(f"  - Individual model results: results/exp1/*/eval_per_ber.csv")
        print("=" * 80)


if __name__ == "__main__":
    main()