#!/usr/bin/env python3
"""
Plot Exp1 evaluation results: RMSE (y) vs BER (x) per variant.

Usage:
  python experiments/plot_exp1_eval.py
  python experiments/plot_exp1_eval.py --csv results/exp1/benchmarks/exp1_eval_20250901_174101.csv
  python experiments/plot_exp1_eval.py --bench_dir results/exp1/benchmarks --out results/exp1/benchmarks/exp1_eval_plot.png
"""

import os
import re
import glob
import argparse
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_BENCH_DIR = os.path.join("results", "exp1", "benchmarks")
FNAME_RE = re.compile(r"exp1_eval_(\d{8}_\d{6})\.csv$")

def _find_latest_csv(bench_dir: str) -> str | None:
    paths = glob.glob(os.path.join(bench_dir, "exp1_eval_*.csv"))
    if not paths:
        return None

    # Prefer timestamp in filename; fall back to mtime.
    def key(p):
        m = FNAME_RE.search(os.path.basename(p))
        if m:
            try:
                return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
            except Exception:
                pass
        return datetime.fromtimestamp(os.path.getmtime(p))
    paths.sort(key=key)
    return paths[-1]

def load_results(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Ensure required columns exist
    needed = {"variant", "ber", "rmse_mean", "rmse_std"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")
    # Clean and sort
    df = df.dropna(subset=["ber", "rmse_mean"])
    df["ber"] = df["ber"].astype(int)
    df = df.sort_values(["variant", "ber"]).reset_index(drop=True)
    return df

def plot_rmse_vs_ber(df: pd.DataFrame, title: str | None = None, show_errorbars: bool = True):
    plt.figure(figsize=(9, 5.5))
    for variant, sub in df.groupby("variant"):
        sub = sub.sort_values("ber")
        x = sub["ber"].values
        y = sub["rmse_mean"].values
        if show_errorbars and "rmse_std" in sub.columns:
            yerr = sub["rmse_std"].values
            plt.errorbar(x, y, yerr=yerr, fmt="-o", capsize=3, label=variant)
        else:
            plt.plot(x, y, "-o", label=variant)

    plt.xlabel("BER")
    plt.ylabel("RMSE")
    plt.title(title or "Exp1 Evaluation: RMSE vs BER")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(title="Variant", ncol=2, fontsize=9)
    # Ensure integer ticks for BER if typical 10/20/30/40
    xs = sorted(df["ber"].unique().tolist())
    if xs and all(isinstance(v, (int, float)) for v in xs):
        plt.xticks(xs)

    plt.tight_layout()

def main():
    ap = argparse.ArgumentParser(description="Plot RMSE vs BER from Exp1 benchmark CSVs.")
    ap.add_argument("--bench_dir", default=DEFAULT_BENCH_DIR, help="Directory with exp1_eval_*.csv")
    ap.add_argument("--csv", default=None, help="Path to a specific CSV (overrides --bench_dir)")
    ap.add_argument("--out", default=None, help="Output image path (.png/.pdf). Default: auto in bench_dir.")
    ap.add_argument("--no_errorbars", action="store_true", help="Disable RMSE stddev error bars.")
    args = ap.parse_args()

    bench_dir = args.bench_dir
    csv_path = args.csv or _find_latest_csv(bench_dir)
    if not csv_path or not os.path.isfile(csv_path):
        raise SystemExit(f"No CSV found. Looked in: {bench_dir}")

    df = load_results(csv_path)
    ts = os.path.splitext(os.path.basename(csv_path))[0].replace("exp1_eval_", "")

    title = f"Exp1 Evaluation: RMSE vs BER (run {ts})"
    plot_rmse_vs_ber(df, title=title, show_errorbars=not args.no_errorbars)

    out_path = args.out
    if out_path is None:
        out_path = os.path.join(bench_dir, f"exp1_eval_plot_{ts}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"[WROTE] {os.path.abspath(out_path)}")

    # Optional: show interactively if running in a desktop session
    # plt.show()

if __name__ == "__main__":
    main()
