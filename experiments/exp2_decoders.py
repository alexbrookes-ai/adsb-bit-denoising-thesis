#!/usr/bin/env python3
"""
experiments/exp2_decoders.py
----------------------------------------------------------------------
Experiment 2: Decoder ablations (DROP-IN, updated 2026-01-11)

Orchestrates runs of exp1_run.py for combinations of:
  encoders:    [cnn, cnn_attn]
  decoders:    [deep_forest, mdn_moe]
  repeats:     3 (default)

Updates:
- ROBUSTNESS: Wraps subprocess in try/except to survive single-run crashes.
- RESUME: Automatically skips runs that already have 'eval_per_file.csv'.
- MEMORY: Relying on updated exp1_run.py (memory growth) to handle VRAM.
"""

import os
import sys
import json
import time
import shutil
import argparse
import subprocess
import traceback
from datetime import datetime

try:
    import pandas as pd
except ImportError:
    pd = None

# Repo paths
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")
EXP2_OUT_ROOT = os.path.join(REPO_ROOT, "results", "exp2", "decoders")

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _rm_tree(p: str):
    if os.path.isdir(p):
        shutil.rmtree(p, ignore_errors=True)

def _ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _run_cmd(cmd, env=None):
    print(f"[CMD] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)

def _read_csv(path: str):
    if pd is not None:
        return pd.read_csv(path)
    # fallback minimal csv reader
    import csv
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))

def _write_csv_df(df, path: str):
    if pd is not None:
        df.to_csv(path, index=False)
        return
    # fallback list[dict]
    import csv
    if not df:
        return
    keys = list(df[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(df)

def main():
    ap = argparse.ArgumentParser(description="Exp2: Decoder ablations via exp1_run.py")

    ap.add_argument("--encoders", nargs="+", default=["cnn", "cnn_attn"],
                    help="Encoder variants to run (expects exp1_<encoder>.yaml in configs/).")
    
    ap.add_argument("--decoders", nargs="+", default=["deep_forest", "mdn_moe"],
                    help="Decoder types to run: deep_forest | mdn_moe.")

    ap.add_argument("--repeats", type=int, default=3, help="Number of repeats per (encoder,decoder).")
    ap.add_argument("--seed0", type=int, default=1337, help="Base seed; repeat r uses seed0+r.")

    # Passthroughs
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    ap.add_argument("--batch_size", type=int, default=None, help="Override batch_size.")
    ap.add_argument("--max_train_windows", type=int, default=None, help="Override max_train_windows.")
    ap.add_argument("--eval_n_per_ber", type=int, default=None, help="Override eval_n_per_ber.")
    ap.add_argument("--eval_save_bits_npz", action="store_true", help="Enable eval_bits.npz export.")

    # AoO / Superwindow packing
    ap.add_argument("--ao_k", type=int, default=None, help="Enable AoO superwindow packing with k windows.")
    ap.add_argument("--ao_stride", type=int, default=None, help="AoO stride.")

    ap.add_argument("--clean", action="store_true", help="Delete results/exp2/decoders before running.")
    ap.add_argument("--dry_run", action="store_true", help="Print commands but do not execute.")
    ap.add_argument("--force_rerun", action="store_true", help="Do not skip existing finished runs.")

    args = ap.parse_args()

    if args.clean:
        print(f"[WARN] Cleaning {EXP2_OUT_ROOT}...")
        _rm_tree(EXP2_OUT_ROOT)
        # Sleep briefly to let OS release file locks if any
        time.sleep(1)

    _ensure_dir(EXP2_OUT_ROOT)

    # We reuse a single run_id for the *batch* start time, or generate unique ones?
    # Usually better to have a fixed ID for the batch.
    batch_id = _ts()

    # We will collect successful rows for the summary
    per_file_rows = []
    per_ber_rows = []

    print(f"--- Starting Exp2 Decoder Sweep [Batch: {batch_id}] ---")
    print(f"Encoders: {args.encoders}")
    print(f"Decoders: {args.decoders}")
    print(f"Repeats:  {args.repeats}")

    for enc in args.encoders:
        # Resolve config path
        cfg_name = f"exp1_{enc}.yaml"
        cfg_path = os.path.join(CFG_DIR, cfg_name)
        if not os.path.isfile(cfg_path):
            print(f"[SKIP] Missing config for encoder {enc}: {cfg_path}")
            continue

        for dec in args.decoders:
            for r in range(args.repeats):
                seed = int(args.seed0) + int(r)
                
                # Construct a consistent run name so we can resume if interrupted
                # We do NOT include the timestamp in the folder name for "resume" logic to work,
                # unless you want unique folders every time. 
                # To support resume, we use a deterministic name:
                run_name = f"exp2_{enc}_{dec}_r{r+1}_s{seed}"
                
                out_dir = os.path.join(EXP2_OUT_ROOT, run_name)
                
                # Resume check
                done_marker = os.path.join(out_dir, "eval_per_file.csv")
                if os.path.isfile(done_marker) and not args.force_rerun:
                    print(f"[RESUME] Run {run_name} already done. Skipping.")
                else:
                    # Setup config override
                    override = {
                        "paths": {"out_root": os.path.join("results", "exp2", "decoders")},
                        "seed": seed,
                        "decoder": {"type": str(dec)},
                    }

                    if args.epochs is not None:
                        override.setdefault("training", {})["epochs"] = int(args.epochs)
                    if args.batch_size is not None:
                        override.setdefault("training", {})["batch_size"] = int(args.batch_size)
                    if args.max_train_windows is not None:
                        # This isn't a standard config key, but we pass it via CLI to exp1_run
                        pass 
                    if args.eval_n_per_ber is not None:
                        override.setdefault("evaluation", {})["n_per_ber"] = int(args.eval_n_per_ber)
                    if args.eval_save_bits_npz:
                        override.setdefault("evaluation", {})["save_bits_npz"] = True

                    _ensure_dir(out_dir)
                    override_path = os.path.join(out_dir, "config_override.json")
                    with open(override_path, "w") as f:
                        json.dump(override, f, indent=2, sort_keys=True)

                    # Build command
                    cmd = [
                        sys.executable,
                        os.path.join("experiments", "exp1_run.py"),
                        "--config", cfg_path,
                        "--config_override", override_path,
                        "--run_name", run_name,
                    ]

                    # Append CLI args that exp1_run.py accepts directly
                    if args.max_train_windows is not None:
                        cmd += ["--max_train_windows", str(int(args.max_train_windows))]
                    
                    # Pass AoO args
                    if args.ao_k is not None:
                        cmd += ["--ao_k", str(int(args.ao_k))]
                    if args.ao_stride is not None:
                        cmd += ["--ao_stride", str(int(args.ao_stride))]

                    # Execute
                    if args.dry_run:
                        print(f"[DRY] {' '.join(cmd)}")
                    else:
                        t0 = time.time()
                        try:
                            _run_cmd(cmd)
                            dt = time.time() - t0
                            print(f"[DONE] {run_name} elapsed={dt:.1f}s")
                        except subprocess.CalledProcessError as e:
                            print(f"\n[ERROR] Run {run_name} failed with exit code {e.returncode}.")
                            print(f"[ERROR] Check logs in {out_dir}. Continuing to next run...\n")
                            # We continue the loop so one failure doesn't stop the whole sweep
                            continue
                        except Exception as e:
                            print(f"\n[CRITICAL] Unexpected error launching {run_name}: {e}")
                            traceback.print_exc()
                            continue

                # Collect results (whether just ran or resumed)
                eval_file_csv = os.path.join(out_dir, "eval_per_file.csv")
                eval_ber_csv = os.path.join(out_dir, "eval_per_ber.csv")

                if os.path.isfile(eval_file_csv):
                    try:
                        if pd is not None:
                            df = pd.read_csv(eval_file_csv)
                            df["run_name"] = run_name
                            df["encoder"] = enc
                            df["decoder"] = dec
                            df["repeat"] = r + 1
                            per_file_rows.append(df)
                        else:
                            rows = _read_csv(eval_file_csv)
                            for row in rows:
                                row["run_name"] = run_name
                                row["encoder"] = enc
                                row["decoder"] = dec
                                row["repeat"] = r + 1
                            per_file_rows.extend(rows)
                    except Exception as e:
                        print(f"[WARN] Failed reading {eval_file_csv}: {e}")

                if os.path.isfile(eval_ber_csv):
                    try:
                        if pd is not None:
                            df = pd.read_csv(eval_ber_csv)
                            df["run_name"] = run_name
                            df["encoder"] = enc
                            df["decoder"] = dec
                            df["repeat"] = r + 1
                            per_ber_rows.append(df)
                        else:
                            rows = _read_csv(eval_ber_csv)
                            for row in rows:
                                row["run_name"] = run_name
                                row["encoder"] = enc
                                row["decoder"] = dec
                                row["repeat"] = r + 1
                            per_ber_rows.extend(rows)
                    except Exception as e:
                        print(f"[WARN] Failed reading {eval_ber_csv}: {e}")

    # Aggregation
    print("\n--- Aggregating Results ---")
    summary_file_path = os.path.join(EXP2_OUT_ROOT, "summary_per_file.csv")
    summary_ber_path = os.path.join(EXP2_OUT_ROOT, "summary_per_ber.csv")

    if pd is not None:
        if per_file_rows:
            df_all_f = pd.concat(per_file_rows, ignore_index=True)
            df_all_f.to_csv(summary_file_path, index=False)
            print(f"[SAVED] {summary_file_path}")
        
        if per_ber_rows:
            df_all_b = pd.concat(per_ber_rows, ignore_index=True)
            df_all_b.to_csv(summary_ber_path, index=False)
            print(f"[SAVED] {summary_ber_path}")

            # Print readable table
            agg = (
                df_all_b.groupby(["encoder", "decoder", "ber"])["rmse"]
                .agg(["count", "mean", "std"])
                .reset_index()
                .sort_values(["encoder", "decoder", "ber"])
            )
            print("\n[SUMMARY] RMSE Mean ± Std (over repeats):")
            print(agg.to_string(index=False))
    else:
        if per_file_rows:
            _write_csv_df(per_file_rows, summary_file_path)
        if per_ber_rows:
            _write_csv_df(per_ber_rows, summary_ber_path)
        print("[INFO] Saved summaries (pandas not installed, used CSV fallback).")

    print("\n[OK] Exp2 complete.")

if __name__ == "__main__":
    main()