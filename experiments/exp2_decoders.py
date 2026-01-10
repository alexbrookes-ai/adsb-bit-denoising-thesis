#!/usr/bin/env python3
"""
experiments/exp2_decoders.py
----------------------------------------------------------------------
Experiment 2: Decoder ablations driven via experiments/exp1_run.py

Runs:
  encoders:    cnn, cnn_attn
  decoders:    deep_forest, mdn_moe
  baseline:    MLP (reuse existing exp1 results; not re-run here)

Outputs under:
  results/exp2/decoders/<run_name>/

Also writes aggregated summaries:
  results/exp2/decoders/summary_per_file.csv
  results/exp2/decoders/summary_per_ber.csv
"""

import os
import sys
import json
import time
import shutil
import argparse
import subprocess
from datetime import datetime

try:
    import pandas as pd
except Exception:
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
    print("[CMD]", " ".join(cmd))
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
                    help="Decoder types to run: deep_forest | mdn_moe (and later cond_flow).")

    ap.add_argument("--repeats", type=int, default=3, help="Number of repeats per (encoder,decoder).")
    ap.add_argument("--seed0", type=int, default=1337, help="Base seed; repeat r uses seed0+r.")

    ap.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    ap.add_argument("--batch_size", type=int, default=None, help="Override batch_size.")
    ap.add_argument("--max_train_windows", type=int, default=None, help="Override max_train_windows.")
    ap.add_argument("--eval_n_per_ber", type=int, default=None, help="Override eval_n_per_ber.")
    ap.add_argument("--eval_save_bits_npz", action="store_true", help="Enable eval_bits.npz export.")

    # If your cnn_attn best result relied on AoO/superwindow packing, set these.
    ap.add_argument("--ao_k", type=int, default=None, help="Enable AoO superwindow packing with k windows.")
    ap.add_argument("--ao_stride", type=int, default=None, help="AoO stride; default handled by exp1_run.py")

    ap.add_argument("--clean", action="store_true",
                    help="Delete results/exp2/decoders before running.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print commands but do not execute.")

    args = ap.parse_args()

    if args.clean:
        _rm_tree(EXP2_OUT_ROOT)

    _ensure_dir(EXP2_OUT_ROOT)

    # Collect outputs for aggregation
    per_file_rows = []
    per_ber_rows = []

    run_id = _ts()

    for enc in args.encoders:
        cfg_path = os.path.join(CFG_DIR, f"exp1_{enc}.yaml")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Missing config: {cfg_path}")

        for dec in args.decoders:
            for r in range(args.repeats):
                seed = int(args.seed0) + int(r)

                # Give each run a unique name
                run_name = f"exp2_{enc}_{dec}_r{r+1}_{run_id}"

                # Override file written next to outputs for reproducibility
                override = {
                    "paths": {"out_root": os.path.join("results", "exp2", "decoders")},
                    "seed": seed,
                    "decoder": {"type": str(dec)},
                }

                if args.epochs is not None:
                    override["epochs"] = int(args.epochs)
                if args.batch_size is not None:
                    override["batch_size"] = int(args.batch_size)
                if args.max_train_windows is not None:
                    override["max_train_windows"] = int(args.max_train_windows)
                if args.eval_n_per_ber is not None:
                    override["eval_n_per_ber"] = int(args.eval_n_per_ber)
                if args.eval_save_bits_npz:
                    override["eval_save_bits_npz"] = True

                # Write override JSON
                out_dir = os.path.join(EXP2_OUT_ROOT, run_name)
                _ensure_dir(out_dir)
                override_path = os.path.join(out_dir, "config_override.json")
                with open(override_path, "w") as f:
                    json.dump(override, f, indent=2, sort_keys=True)

                cmd = [
                    sys.executable,
                    os.path.join("experiments", "exp1_run.py"),
                    "--config", cfg_path,
                    "--config_override", override_path,
                    "--run_name", run_name,
                ]

                # Pass AoO knobs through exp1_run.py (it will adjust run name too,
                # but --run_name wins, so we control it here).
                if args.ao_k is not None:
                    cmd += ["--ao_k", str(int(args.ao_k))]
                    if args.ao_stride is not None:
                        cmd += ["--ao_stride", str(int(args.ao_stride))]

                # Optional pass-through overrides (these are in exp1_run.py too,
                # but we already set them via override.json; redundancy is fine).
                if args.epochs is not None:
                    cmd += ["--epochs", str(int(args.epochs))]
                if args.batch_size is not None:
                    cmd += ["--batch_size", str(int(args.batch_size))]
                if args.max_train_windows is not None:
                    cmd += ["--max_train_windows", str(int(args.max_train_windows))]
                if args.eval_n_per_ber is not None:
                    cmd += ["--eval_n_per_ber", str(int(args.eval_n_per_ber))]
                if args.eval_save_bits_npz:
                    cmd += ["--eval_save_bits_npz"]

                print(f"\n[RUN] encoder={enc} decoder={dec} repeat={r+1}/{args.repeats} seed={seed}")
                if args.dry_run:
                    print("[DRY_RUN]", " ".join(cmd))
                    continue

                t0 = time.time()
                _run_cmd(cmd, env=None)
                dt = time.time() - t0
                print(f"[DONE] {run_name}  elapsed={dt:.1f}s")

                # Read per-ber and per-file eval logs produced by exp1_run.py
                eval_per_file = os.path.join(out_dir, "eval_per_file.csv")
                eval_per_ber = os.path.join(out_dir, "eval_per_ber.csv")

                if os.path.isfile(eval_per_file):
                    if pd is not None:
                        df_f = pd.read_csv(eval_per_file)
                        df_f["run_name"] = run_name
                        df_f["encoder"] = enc
                        df_f["decoder"] = dec
                        df_f["repeat"] = r + 1
                        df_f["seed"] = seed
                        per_file_rows.append(df_f)
                    else:
                        rows = _read_csv(eval_per_file)
                        for row in rows:
                            row["run_name"] = run_name
                            row["encoder"] = enc
                            row["decoder"] = dec
                            row["repeat"] = r + 1
                            row["seed"] = seed
                        per_file_rows.extend(rows)

                if os.path.isfile(eval_per_ber):
                    if pd is not None:
                        df_b = pd.read_csv(eval_per_ber)
                        df_b["run_name"] = run_name
                        df_b["encoder"] = enc
                        df_b["decoder"] = dec
                        df_b["repeat"] = r + 1
                        df_b["seed"] = seed
                        per_ber_rows.append(df_b)
                    else:
                        rows = _read_csv(eval_per_ber)
                        for row in rows:
                            row["run_name"] = run_name
                            row["encoder"] = enc
                            row["decoder"] = dec
                            row["repeat"] = r + 1
                            row["seed"] = seed
                        per_ber_rows.extend(rows)

    # Aggregate summaries
    summary_file_path = os.path.join(EXP2_OUT_ROOT, "summary_per_file.csv")
    summary_ber_path = os.path.join(EXP2_OUT_ROOT, "summary_per_ber.csv")

    if pd is not None:
        if per_file_rows:
            df_all_f = pd.concat(per_file_rows, ignore_index=True)
            df_all_f.to_csv(summary_file_path, index=False)
            print("[LOGGED]", summary_file_path)

        if per_ber_rows:
            df_all_b = pd.concat(per_ber_rows, ignore_index=True)
            df_all_b.to_csv(summary_ber_path, index=False)
            print("[LOGGED]", summary_ber_path)

            # Also print an aggregated mean±std table per (encoder,decoder,ber)
            agg = (
                df_all_b.groupby(["encoder", "decoder", "ber"])["mean"]
                .agg(["count", "mean", "std", "min", "max"])
                .reset_index()
                .sort_values(["encoder", "decoder", "ber"])
            )
            print("\n[AGG] mean RMSE across repeats (from per-ber means)")
            print(agg.to_string(index=False))
    else:
        if per_file_rows:
            _write_csv_df(per_file_rows, summary_file_path)
            print("[LOGGED]", summary_file_path)
        if per_ber_rows:
            _write_csv_df(per_ber_rows, summary_ber_path)
            print("[LOGGED]", summary_ber_path)

    print("\n[OK] Exp2 decoder ablations complete.")
    print("Note: MLP baseline is assumed to be available from prior exp1 runs.")


if __name__ == "__main__":
    main()
