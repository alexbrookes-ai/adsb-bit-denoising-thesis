#!/usr/bin/env python3
"""
experiments/exp2_hypothesis_test.py
----------------------------------------------------------------------
Hypothesis test for "improves with BER" behavior.

Robust run discovery (updated 2026-01-18):
- Recursively finds run directories under --root by looking for eval CSV artifacts
  (eval_per_ber.csv or eval_per_file.csv or per-sample eval_samples.csv).
- Does NOT assume run dirs are direct children of --root.
- Does NOT assume encoder/decoder names lack underscores.
- Tries to read encoder/decoder from effective_config.json (preferred).
  Falls back to parsing directory name with a heuristic.

Outputs:
  --out/
    manifest.json
    ALL_summary_only.csv                 (if only summary evals exist)
    ALL_per_ber_metrics.csv              (if per-sample exists)
    SUMMARY_hypothesis_per_ber.csv       (if per-sample exists)
    ALL_tail_slices.csv                  (if per-sample exists)
    SUMMARY_tail_slices.csv              (if per-sample exists)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None


# ----------------------------
# Config / heuristics
# ----------------------------

_PER_SAMPLE_CANDIDATES = (
    "eval_samples.csv",
    "eval_predictions.csv",
    "eval_rows.csv",
    "eval_examples.csv",
)

_SUMMARY_CANDIDATES = (
    "eval_per_file.csv",
    "eval_per_ber.csv",
)

# If folder-name parsing is needed, this helps disambiguate.
# Add more decoders here if you add them later.
_KNOWN_DECODERS = (
    "deep_forest",
    "mdn_moe",
    "mlp",
    "linear",
)

_TRUE_KEYS = ("y_true", "true", "target", "y")
_PRED_KEYS = ("y_pred", "pred", "prediction", "yhat")
_BER_KEYS  = ("ber", "ber_level", "noise_ber")
_FILE_KEYS = ("file", "file_id", "basename", "source_file")


@dataclass(frozen=True)
class RunId:
    encoder: str
    decoder: str
    repeat: int
    run_dir: str
    run_name: str


# ----------------------------
# Small utilities
# ----------------------------

def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_csv(path: str) -> "pd.DataFrame":
    if pd is None:
        raise RuntimeError("pandas is required. Please `pip install pandas`.")
    return pd.read_csv(path)


def _find_first_existing(run_dir: str, candidates: Tuple[str, ...]) -> Optional[str]:
    for name in candidates:
        p = os.path.join(run_dir, name)
        if os.path.isfile(p):
            return p
    return None


def _pick_column(df: "pd.DataFrame", keys: Tuple[str, ...]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for k in keys:
        if k.lower() in cols:
            return cols[k.lower()]
    return None


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return float("nan")
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa == 0.0 or sb == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _bin_tail_slices(abs_dev: np.ndarray, n_bins: int) -> np.ndarray:
    abs_dev = np.asarray(abs_dev, dtype=np.float64)
    if abs_dev.size == 0:
        return np.array([], dtype=np.int32)

    uniq = np.unique(abs_dev)
    if uniq.size < max(5, n_bins):
        lo = float(np.min(abs_dev))
        hi = float(np.max(abs_dev))
        if hi == lo:
            return np.zeros_like(abs_dev, dtype=np.int32)
        edges = np.linspace(lo, hi, n_bins + 1)
        return np.clip(np.digitize(abs_dev, edges[1:-1], right=False), 0, n_bins - 1).astype(np.int32)

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(abs_dev, qs)
    edges = np.maximum.accumulate(edges)
    if float(edges[-1]) == float(edges[0]):
        return np.zeros_like(abs_dev, dtype=np.int32)
    return np.clip(np.digitize(abs_dev, edges[1:-1], right=False), 0, n_bins - 1).astype(np.int32)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _get_nested(cfg: dict, path: Tuple[str, ...]) -> Optional[object]:
    cur = cfg
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _infer_encoder_decoder_from_effective_config(run_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Tries hard to infer encoder/decoder from effective_config.json.
    """
    eff = os.path.join(run_dir, "effective_config.json")
    cfg = _read_json(eff)
    if not isinstance(cfg, dict):
        return (None, None)

    # Common key patterns (keep permissive)
    encoder_paths = (
        ("model", "encoder"),
        ("model", "encoder_type"),
        ("encoder", "type"),
        ("encoder_type",),
    )
    decoder_paths = (
        ("model", "decoder"),
        ("model", "decoder_type"),
        ("decoder", "type"),
        ("decoder_type",),
    )

    enc = None
    dec = None

    for p in encoder_paths:
        v = _get_nested(cfg, p)
        if isinstance(v, str) and v.strip():
            enc = v.strip()
            break

    for p in decoder_paths:
        v = _get_nested(cfg, p)
        if isinstance(v, str) and v.strip():
            dec = v.strip()
            break

    # If model config nests under something else, try a shallow scan
    if enc is None:
        for k in ("encoder", "encoder_type"):
            v = cfg.get(k)
            if isinstance(v, str) and v.strip():
                enc = v.strip()
                break

    if dec is None:
        for k in ("decoder", "decoder_type"):
            v = cfg.get(k)
            if isinstance(v, str) and v.strip():
                dec = v.strip()
                break

    return (enc, dec)


def _infer_repeat_from_name(name: str) -> int:
    m = re.search(r"_r(\d+)(?:_|$)", name)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    return -1


def _infer_encoder_decoder_from_dirname(name: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Fallback parsing from run dir basename.
    Expected something like:
      exp2_<encoder>_<decoder>_r<k>_YYYYMMDD_HHMMSS
    But encoder/decoder may contain underscores.

    Strategy:
    - Strip leading "exp2_" if present.
    - Cut at "_r<k>_".
    - Identify decoder by checking known decoder suffixes.
    """
    base = name
    if base.startswith("exp2_"):
        base = base[len("exp2_"):]
    # cut at _r
    m = re.search(r"_r\d+(?:_|$)", base)
    if not m:
        return (None, None)
    left = base[:m.start()]  # encoder + "_" + decoder

    # Find decoder as a suffix match
    for dec in _KNOWN_DECODERS:
        if left == dec:
            continue
        if left.endswith("_" + dec):
            enc = left[:-(len(dec) + 1)]
            if enc:
                return (enc, dec)

    # Last resort: split once (may be wrong if both have underscores)
    parts = left.split("_")
    if len(parts) >= 2:
        return ("_".join(parts[:-1]), parts[-1])

    return (None, None)


# ----------------------------
# Run discovery (recursive)
# ----------------------------

def _is_run_dir(dirpath: str, filenames: List[str]) -> bool:
    fnset = set(filenames)
    if any(x in fnset for x in _PER_SAMPLE_CANDIDATES):
        return True
    if any(x in fnset for x in _SUMMARY_CANDIDATES):
        return True
    return False


def _discover_runs_recursive(root: str) -> List[RunId]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Root directory not found: {root}")

    runs: List[RunId] = []
    for dirpath, _, filenames in os.walk(root):
        if not _is_run_dir(dirpath, filenames):
            continue

        run_name = os.path.basename(dirpath)

        # Best: read encoder/decoder from effective_config.json
        enc, dec = _infer_encoder_decoder_from_effective_config(dirpath)

        # Fallback: parse from dirname
        if enc is None or dec is None:
            enc2, dec2 = _infer_encoder_decoder_from_dirname(run_name)
            enc = enc or enc2
            dec = dec or dec2

        # Repeat from name
        rep = _infer_repeat_from_name(run_name)

        # If still unknown, keep but mark unknowns
        if enc is None:
            enc = "unknown"
        if dec is None:
            dec = "unknown"

        runs.append(RunId(encoder=enc, decoder=dec, repeat=rep, run_dir=dirpath, run_name=run_name))

    # Deduplicate (os.walk can’t double-hit, but be safe)
    uniq: Dict[str, RunId] = {}
    for r in runs:
        uniq[r.run_dir] = r
    return list(sorted(uniq.values(), key=lambda r: r.run_dir))


# ----------------------------
# Diagnostics
# ----------------------------

def compute_per_sample_diagnostics(run: RunId, df: "pd.DataFrame", out_dir: str, n_tail_bins: int):
    true_col = _pick_column(df, _TRUE_KEYS)
    pred_col = _pick_column(df, _PRED_KEYS)
    ber_col  = _pick_column(df, _BER_KEYS)

    missing = [name for name, col in [("true", true_col), ("pred", pred_col), ("ber", ber_col)] if col is None]
    if missing:
        raise ValueError(
            f"Run {run.run_name}: per-sample CSV missing required columns {missing}. "
            f"Found columns={list(df.columns)}"
        )

    d = df.copy()
    d[ber_col] = d[ber_col].astype(float).round().astype(int)

    y_true_all = d[true_col].to_numpy(dtype=np.float64)
    mu = float(np.mean(y_true_all)) if y_true_all.size else float("nan")

    rows_metrics = []
    rows_tail = []

    for ber, g in d.groupby(ber_col):
        y_true = g[true_col].to_numpy(dtype=np.float64)
        y_pred = g[pred_col].to_numpy(dtype=np.float64)

        y_mu = np.full_like(y_true, mu, dtype=np.float64)

        rmse_model = _rmse(y_pred, y_true)
        mae_model = _mae(y_pred, y_true)
        rmse_mu = _rmse(y_mu, y_true)

        std_true = float(np.std(y_true)) if y_true.size else float("nan")
        std_pred = float(np.std(y_pred)) if y_pred.size else float("nan")
        shrink_ratio = (std_pred / std_true) if (std_true and not math.isnan(std_true) and std_true > 0) else float("nan")
        corr = _pearson_corr(y_pred, y_true)

        rows_metrics.append({
            "encoder": run.encoder,
            "decoder": run.decoder,
            "repeat": run.repeat,
            "ber": int(ber),
            "n": int(y_true.size),
            "mu_true_eval": mu,
            "rmse_model": rmse_model,
            "mae_model": mae_model,
            "rmse_mu_baseline": rmse_mu,
            "rmse_gain_vs_mu": (rmse_mu - rmse_model),
            "std_true": std_true,
            "std_pred": std_pred,
            "shrink_ratio": shrink_ratio,
            "pearson_corr": corr,
        })

        abs_dev = np.abs(y_true - mu)
        bin_idx = _bin_tail_slices(abs_dev, n_tail_bins)

        for b in range(n_tail_bins):
            mask = (bin_idx == b)
            if not np.any(mask):
                continue
            yt = y_true[mask]
            yp = y_pred[mask]
            yb = np.full_like(yt, mu, dtype=np.float64)

            rows_tail.append({
                "encoder": run.encoder,
                "decoder": run.decoder,
                "repeat": run.repeat,
                "ber": int(ber),
                "tail_bin": int(b),
                "n": int(yt.size),
                "abs_dev_mean": float(np.mean(np.abs(yt - mu))),
                "rmse_model": _rmse(yp, yt),
                "rmse_mu_baseline": _rmse(yb, yt),
                "rmse_gain_vs_mu": (_rmse(yb, yt) - _rmse(yp, yt)),
            })

    metrics_df = pd.DataFrame(rows_metrics)
    tail_df = pd.DataFrame(rows_tail)

    tag = f"{run.encoder}_{run.decoder}_r{run.repeat if run.repeat >= 0 else 'x'}"
    metrics_df.to_csv(os.path.join(out_dir, f"per_ber_metrics__{tag}.csv"), index=False)
    tail_df.to_csv(os.path.join(out_dir, f"tail_slices__{tag}.csv"), index=False)

    return metrics_df, tail_df


def compute_summary_only(run: RunId) -> Optional["pd.DataFrame"]:
    per_ber = os.path.join(run.run_dir, "eval_per_ber.csv")
    per_file = os.path.join(run.run_dir, "eval_per_file.csv")

    if os.path.isfile(per_ber):
        df = _read_csv(per_ber)
        rmse_col = _pick_column(df, ("rmse", "rmse_lat", "rmse_value", "rmse_center"))
        ber_col = _pick_column(df, _BER_KEYS)
        if rmse_col and ber_col:
            d = df.rename(columns={rmse_col: "rmse_summary", ber_col: "ber"}).copy()
            d["encoder"] = run.encoder
            d["decoder"] = run.decoder
            d["repeat"] = run.repeat
            d["source"] = "eval_per_ber.csv"
            return d[["encoder", "decoder", "repeat", "ber", "rmse_summary", "source"]]

    if os.path.isfile(per_file):
        df = _read_csv(per_file)
        rmse_col = _pick_column(df, ("rmse", "rmse_lat", "rmse_value", "rmse_center"))
        ber_col = _pick_column(df, _BER_KEYS)
        if rmse_col and ber_col:
            d = df.rename(columns={rmse_col: "rmse_summary", ber_col: "ber"}).copy()
            d["encoder"] = run.encoder
            d["decoder"] = run.decoder
            d["repeat"] = run.repeat
            d["source"] = "eval_per_file.csv"
            return d[["encoder", "decoder", "repeat", "ber", "rmse_summary", "source"]]

    return None


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/exp2/decoders",
                    help="Root directory containing exp2 run folders (can include batch subfolders).")
    ap.add_argument("--out", default="results/exp2/hypothesis_test",
                    help="Output directory for hypothesis diagnostics.")
    ap.add_argument("--tail_bins", type=int, default=10,
                    help="Number of quantile bins for tail-slice RMSE.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if pd is None:
        raise RuntimeError("pandas is required. Please `pip install pandas`.")

    root = args.root
    out_dir = args.out
    _safe_mkdir(out_dir)

    runs = _discover_runs_recursive(root)
    if not runs:
        raise RuntimeError(
            f"No run directories containing eval artifacts were found under: {root}\n"
            f"Looked for any of: {list(_PER_SAMPLE_CANDIDATES) + list(_SUMMARY_CANDIDATES)}"
        )

    all_metrics = []
    all_tails = []
    all_summary = []

    per_sample_runs = 0
    summary_only_runs = 0

    for run in runs:
        per_sample_path = _find_first_existing(run.run_dir, _PER_SAMPLE_CANDIDATES)
        if per_sample_path:
            per_sample_runs += 1
            if not args.quiet:
                print(f"[PER-SAMPLE] {run.run_dir} ({os.path.basename(per_sample_path)})")
            df = _read_csv(per_sample_path)
            mdf, tdf = compute_per_sample_diagnostics(run, df, out_dir, args.tail_bins)
            all_metrics.append(mdf)
            all_tails.append(tdf)
        else:
            summary_only_runs += 1
            if not args.quiet:
                print(f"[SUMMARY] {run.run_dir} (no per-sample CSV found)")
            s = compute_summary_only(run)
            if s is not None:
                all_summary.append(s)

    # Aggregate & write
    manifest = {
        "root": os.path.abspath(root),
        "out": os.path.abspath(out_dir),
        "runs_found": len(runs),
        "runs_with_per_sample": per_sample_runs,
        "runs_summary_only": summary_only_runs,
        "per_sample_candidates": list(_PER_SAMPLE_CANDIDATES),
        "summary_candidates": list(_SUMMARY_CANDIDATES),
        "note": (
            "Full shrinkage/tail diagnostics require per-sample true/pred/ber rows "
            "(e.g., eval_samples.csv). If you only have eval_per_ber.csv, only summary aggregation is possible."
        ),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if all_summary:
        s = pd.concat(all_summary, ignore_index=True)
        s.to_csv(os.path.join(out_dir, "ALL_summary_only.csv"), index=False)

    if all_metrics:
        metrics = pd.concat(all_metrics, ignore_index=True)
        metrics.to_csv(os.path.join(out_dir, "ALL_per_ber_metrics.csv"), index=False)

        agg = (metrics
               .groupby(["encoder", "decoder", "ber"], as_index=False)
               .agg(
                    rmse_model_mean=("rmse_model", "mean"),
                    rmse_model_std=("rmse_model", "std"),
                    rmse_mu_mean=("rmse_mu_baseline", "mean"),
                    rmse_mu_std=("rmse_mu_baseline", "std"),
                    rmse_gain_mean=("rmse_gain_vs_mu", "mean"),
                    shrink_ratio_mean=("shrink_ratio", "mean"),
                    corr_mean=("pearson_corr", "mean"),
                    n_total=("n", "sum"),
                    repeats=("repeat", "nunique"),
                ))
        agg.to_csv(os.path.join(out_dir, "SUMMARY_hypothesis_per_ber.csv"), index=False)

    if all_tails:
        tails = pd.concat(all_tails, ignore_index=True)
        tails.to_csv(os.path.join(out_dir, "ALL_tail_slices.csv"), index=False)

        tail_agg = (tails
                    .groupby(["encoder", "decoder", "ber", "tail_bin"], as_index=False)
                    .agg(
                        rmse_model_mean=("rmse_model", "mean"),
                        rmse_model_std=("rmse_model", "std"),
                        rmse_mu_mean=("rmse_mu_baseline", "mean"),
                        rmse_mu_std=("rmse_mu_baseline", "std"),
                        rmse_gain_mean=("rmse_gain_vs_mu", "mean"),
                        abs_dev_mean=("abs_dev_mean", "mean"),
                        n_total=("n", "sum"),
                        repeats=("repeat", "nunique"),
                    ))
        tail_agg.to_csv(os.path.join(out_dir, "SUMMARY_tail_slices.csv"), index=False)

    if not args.quiet:
        print(f"\nWrote outputs to: {out_dir}")
        print(f"Runs found: {len(runs)} | per-sample: {per_sample_runs} | summary-only: {summary_only_runs}")
        if per_sample_runs == 0:
            print("\nNOTE: No per-sample eval CSV found in any run dir.")
            print("If you want the full shrinkage/tail test, add eval_samples.csv export in Evaluator (see below).")


if __name__ == "__main__":
    main()
