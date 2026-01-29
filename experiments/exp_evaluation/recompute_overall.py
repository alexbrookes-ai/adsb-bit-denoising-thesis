#!/usr/bin/env python3
"""
recompute_overall.py
------------------------------------------------------------
Recompute an OVERALL evaluation summary that includes:
- RMSE
- TRIM5 RMSE
- Q75 RMSE

Reads from:
  1) <run_dir>/eval_per_file.csv   (preferred; most correct)
  2) <run_dir>/eval_per_ber.csv    (fallback; weighted by n if available)

Writes:
  - <run_dir>/eval_overall.csv
  - <run_dir>/eval_per_ber_with_overall.csv  (per-BER + appended OVERALL row)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _find_col(df: pd.DataFrame, candidates) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _safe_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _overall_from_per_file(df_file: pd.DataFrame) -> pd.DataFrame:
    df_file = _norm_cols(df_file)

    ber_col = _find_col(df_file, ["ber", "ber_level", "berlvl"])
    rmse_col = _find_col(df_file, ["rmse", "rmse_mean", "file_rmse"])
    trim_col = _find_col(df_file, ["trim5", "rmse_trim5", "trim5_rmse", "rmse_tr5", "tr5"])
    q75_col = _find_col(df_file, ["q75", "rmse_q75", "q75_rmse"])

    if rmse_col is None:
        raise ValueError(f"Could not find an RMSE column in eval_per_file.csv. "
                         f"Columns present: {list(df_file.columns)}")

    # Coerce numeric
    df_file[rmse_col] = _safe_float_series(df_file[rmse_col])
    if trim_col is not None:
        df_file[trim_col] = _safe_float_series(df_file[trim_col])
    if q75_col is not None:
        df_file[q75_col] = _safe_float_series(df_file[q75_col])

    # Drop rows where RMSE missing
    dfv = df_file[np.isfinite(df_file[rmse_col].to_numpy())].copy()

    n_total = int(len(dfv))

    def stats(col: Optional[str]) -> Dict[str, float]:
        if col is None:
            return {}
        x = dfv[col].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {}
        return {
            f"mean_{col}": float(np.mean(x)),
            f"std_{col}": float(np.std(x, ddof=1)) if x.size >= 2 else 0.0,
            f"min_{col}": float(np.min(x)),
            f"max_{col}": float(np.max(x)),
        }

    out = {
        "ber": "overall",
        "n": n_total,
    }
    out.update(stats(rmse_col))
    out.update(stats(trim_col))
    out.update(stats(q75_col))

    # Rename keys to match your per-BER naming style if possible
    # (mean_rmse, std_rmse, min, max, mean_rmse_trim5, ...)
    def remap(outd: Dict[str, float]) -> Dict[str, float]:
        rem = {}

        # RMSE
        if f"mean_{rmse_col}" in outd:
            rem["mean_rmse"] = outd[f"mean_{rmse_col}"]
            rem["std_rmse"] = outd.get(f"std_{rmse_col}", np.nan)
            rem["min"] = outd.get(f"min_{rmse_col}", np.nan)
            rem["max"] = outd.get(f"max_{rmse_col}", np.nan)

        # TRIM5
        if trim_col is not None and f"mean_{trim_col}" in outd:
            rem["mean_rmse_trim5"] = outd[f"mean_{trim_col}"]
            rem["std_rmse_trim5"] = outd.get(f"std_{trim_col}", np.nan)
            rem["min_rmse_trim5"] = outd.get(f"min_{trim_col}", np.nan)
            rem["max_rmse_trim5"] = outd.get(f"max_{trim_col}", np.nan)

        # Q75
        if q75_col is not None and f"mean_{q75_col}" in outd:
            rem["mean_rmse_q75"] = outd[f"mean_{q75_col}"]
            rem["std_rmse_q75"] = outd.get(f"std_{q75_col}", np.nan)
            rem["min_rmse_q75"] = outd.get(f"min_{q75_col}", np.nan)
            rem["max_rmse_q75"] = outd.get(f"max_{q75_col}", np.nan)

        return rem

    rem = remap(out)
    final = {"ber": "overall", "n": n_total}
    final.update(rem)

    # Keep BER column name consistent with your eval_per_ber.csv if it uses "ber"
    return pd.DataFrame([final])


def _overall_from_per_ber(df_ber: pd.DataFrame) -> pd.DataFrame:
    """
    Fallback: compute overall from per-BER summary.
    If 'n' exists, use n-weighted mean; otherwise equal-weight mean across BER rows.
    For std/min/max this is only approximate from per-BER stats.
    """
    df_ber = _norm_cols(df_ber)

    ber_col = _find_col(df_ber, ["ber"])
    n_col = _find_col(df_ber, ["n"])

    if ber_col is None:
        raise ValueError(f"Could not find 'ber' column in eval_per_ber.csv. Columns: {list(df_ber.columns)}")

    dfv = df_ber[df_ber[ber_col].astype(str).str.lower() != "overall"].copy()

    # Identify columns we care about (use your existing naming)
    cols = {
        "mean_rmse": _find_col(dfv, ["mean_rmse"]),
        "std_rmse": _find_col(dfv, ["std_rmse"]),
        "min": _find_col(dfv, ["min"]),
        "max": _find_col(dfv, ["max"]),
        "mean_rmse_trim5": _find_col(dfv, ["mean_rmse_trim5"]),
        "std_rmse_trim5": _find_col(dfv, ["std_rmse_trim5"]),
        "min_rmse_trim5": _find_col(dfv, ["min_rmse_trim5"]),
        "max_rmse_trim5": _find_col(dfv, ["max_rmse_trim5"]),
        "mean_rmse_q75": _find_col(dfv, ["mean_rmse_q75"]),
        "std_rmse_q75": _find_col(dfv, ["std_rmse_q75"]),
        "min_rmse_q75": _find_col(dfv, ["min_rmse_q75"]),
        "max_rmse_q75": _find_col(dfv, ["max_rmse_q75"]),
    }

    # Coerce numerics
    for k, c in cols.items():
        if c is not None:
            dfv[c] = _safe_float_series(dfv[c])

    weights = None
    n_total = None
    if n_col is not None:
        dfv[n_col] = _safe_float_series(dfv[n_col]).fillna(0).astype(int)
        if dfv[n_col].sum() > 0:
            weights = dfv[n_col].to_numpy(dtype=float)
            n_total = int(weights.sum())

    def wmean(series: pd.Series) -> float:
        x = series.to_numpy(dtype=float)
        if weights is None:
            return float(np.nanmean(x))
        mask = np.isfinite(x) & np.isfinite(weights) & (weights > 0)
        if not np.any(mask):
            return float(np.nanmean(x))
        return float(np.sum(x[mask] * weights[mask]) / np.sum(weights[mask]))

    out = {"ber": "overall"}
    if n_total is not None:
        out["n"] = n_total

    # Weighted mean of means
    for key in ["mean_rmse", "mean_rmse_trim5", "mean_rmse_q75"]:
        c = cols.get(key)
        if c is not None:
            out[key] = wmean(dfv[c])

    # Approximate mins/maxs across BER mins/maxs (fine as a fallback)
    for key in ["min", "max", "min_rmse_trim5", "max_rmse_trim5", "min_rmse_q75", "max_rmse_q75"]:
        c = cols.get(key)
        if c is not None:
            if key.startswith("min"):
                out[key] = float(np.nanmin(dfv[c].to_numpy(dtype=float)))
            else:
                out[key] = float(np.nanmax(dfv[c].to_numpy(dtype=float)))

    # Approximate std as weighted mean of per-BER stds (not exact)
    for key in ["std_rmse", "std_rmse_trim5", "std_rmse_q75"]:
        c = cols.get(key)
        if c is not None:
            out[key] = wmean(dfv[c])

    return pd.DataFrame([out])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Path to a single run directory (contains eval_per_file.csv).")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print(f"[ERR] run_dir is not a directory: {run_dir}", file=sys.stderr)
        return 2

    per_file_path = os.path.join(run_dir, "eval_per_file.csv")
    per_ber_path = os.path.join(run_dir, "eval_per_ber.csv")

    overall_df = None

    if os.path.exists(per_file_path):
        df_file = pd.read_csv(per_file_path)
        overall_df = _overall_from_per_file(df_file)
        src = "eval_per_file.csv"
    elif os.path.exists(per_ber_path):
        df_ber = pd.read_csv(per_ber_path)
        overall_df = _overall_from_per_ber(df_ber)
        src = "eval_per_ber.csv (fallback)"
    else:
        print(f"[ERR] Could not find eval_per_file.csv or eval_per_ber.csv in: {run_dir}", file=sys.stderr)
        return 2

    # Write eval_overall.csv
    out_overall_path = os.path.join(run_dir, "eval_overall.csv")
    overall_df.to_csv(out_overall_path, index=False)

    # Append to per-BER (if available) into a new file
    if os.path.exists(per_ber_path):
        df_ber = pd.read_csv(per_ber_path)
        df_ber = _norm_cols(df_ber)

        # Avoid duplicate overall rows
        if "ber" in df_ber.columns:
            df_ber = df_ber[df_ber["ber"].astype(str).str.lower() != "overall"].copy()

        # Make columns union so concat is clean
        # Keep original casing not guaranteed; we just write a new file with normalized cols.
        overall_norm = _norm_cols(overall_df)
        all_cols = sorted(set(df_ber.columns).union(set(overall_norm.columns)))
        df_ber2 = df_ber.reindex(columns=all_cols)
        overall2 = overall_norm.reindex(columns=all_cols)

        df_out = pd.concat([df_ber2, overall2], ignore_index=True)
        out_path = os.path.join(run_dir, "eval_per_ber_with_overall.csv")
        df_out.to_csv(out_path, index=False)
    else:
        out_path = None

    # Pretty print
    pd.set_option("display.max_columns", 200)
    print("======================================================================")
    print(f"[OK] Computed OVERALL from: {src}")
    print(f"[OK] Wrote: {out_overall_path}")
    if out_path is not None:
        print(f"[OK] Wrote: {out_path}")
    print("----------------------------------------------------------------------")
    print(overall_df.to_string(index=False))
    print("======================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())