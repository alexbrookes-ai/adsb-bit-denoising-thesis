#!/usr/bin/env python3
"""
exp7_rf_eval.py
----------------------------------------------------------------------
Standalone RF baseline evaluation against the frozen exp7 eval manifest.

Motivation
----------
The original exp7_final_comparison.py successfully evaluated the custom
CNN+MLP model but produced an empty RF section.  This script reproduces
the RF arm only, consuming the same eval_manifest.json so results are
directly comparable (same files, same BERs, same splits).

What this script does
---------------------
1.  Loads eval_manifest.json  (keys = BER strings, values = noisy .npz paths)
2.  For each of N_REPEATS independent repetitions:
      a. Trains one RF on randomly sampled training files (same logic as
         the original: per-BER, per-noise-type random pick, capped at
         --max_train_windows)
      b. Evaluates the RF on every file in the manifest
      c. Writes per-rep CSVs:
           rf/rep{i}/eval_per_ber.csv
           rf/rep{i}/eval_per_file.csv
           rf/rep{i}/residuals_per_file.csv
           rf/rep{i}/bit_error_rate_per_ber.csv
           rf/rep{i}/rf_model.joblib
3.  Writes global summary CSVs (same schema as exp7):
           exp7_rf_all_runs.csv
           exp7_rf_summary_by_method_ber.csv
           exp7_rf_summary_by_method.csv
           exp7_rf_bit_error_rates.csv
           exp7_rf_residual_summary.csv
4.  Writes a plain-text summary table (exp7_rf_summary.txt) that slots
    directly into the original exp7_summary.txt RF-vs-custom_model
    comparison tables.

Usage
-----
# Minimal (point at your data and existing manifest)
python3 exp7_rf_eval.py \
  --manifest    results/exp7/final/eval_manifest.json \
  --noise_dir   data/Train_Validation \
  --clean_dir   data/clean \
  --out_root    results/exp7/final \
  --seed 1337   --repeats 5

# Override RF hyperparameters if needed
python3 exp7_rf_eval.py \
  --manifest    results/exp7/final/eval_manifest.json \
  --noise_dir   data/Train_Validation \
  --clean_dir   data/clean \
  --out_root    results/exp7/final \
  --seed 1337   --repeats 5 \
  --rf_estimators 200 \
  --rf_max_depth 20 \
  --rf_min_samples_leaf 1 \
  --max_train_windows 512 \
  --receptive_field 257

IEEE 754 bit layout (bit_00 = MSB):
  bit_00           : sign
  bit_01..bit_08   : exponent (8 bits)
  bit_09..bit_31   : mantissa (23 bits)
----------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── repo root on path ──────────────────────────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── optional deps ──────────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    tf.config.run_functions_eagerly(False)
except Exception:
    tf = None

try:
    from data_processing.loader import load_one_pair_by_paths
    _LOAD_ERR = None
except Exception as e:
    load_one_pair_by_paths = None
    _LOAD_ERR = e

try:
    from data_processing.bit_utils import tensor_to_float
    _TENSOR_ERR = None
except Exception as e:
    tensor_to_float = None
    _TENSOR_ERR = e

try:
    from sklearn.ensemble import RandomForestRegressor
    import joblib as _joblib
except Exception:
    RandomForestRegressor = None
    _joblib = None

try:
    import pandas as pd
except Exception:
    pd = None

# ── constants (mirror exp7_final_comparison.py) ────────────────────────────────
METRIC_PLAIN = "mean_rmse"
METRIC_TRIM  = "mean_rmse_trim5"

BIT_NAMES = [f"bit_{i:02d}" for i in range(32)]
BIT_GROUPS = (
    ["bit_00"],
    [f"bit_{i:02d}" for i in range(1, 9)],
    [f"bit_{i:02d}" for i in range(9, 32)],
)
BIT_GROUP_LABELS = ["sign", "exponent", "mantissa"]

BER_TOKEN_RE = re.compile(r"BER(\d{1,3})(?=[^/\\]*$)")
NPZ_EXT      = (".npz",)
LEGACY_EXTS  = (".gv", ".csv.gz", ".csv", ".gz")


# ═══════════════════════════════════════════════════════════════════════════════
#  File-discovery helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_ber(fname: str) -> Optional[int]:
    m = BER_TOKEN_RE.search(fname)
    return int(m.group(1)) if m else None


def _walk_noise(noise_dir: str, exts: Tuple[str, ...]) -> List[str]:
    out = []
    for root, _, files in os.walk(noise_dir):
        for f in files:
            if not f.endswith(exts):
                continue
            if _extract_ber(f) is None:
                continue
            out.append(os.path.join(root, f))
    return sorted(out)


def _prefer_npz(noise_dir: str) -> Tuple[Tuple[str, ...], str]:
    if _walk_noise(noise_dir, NPZ_EXT):
        return NPZ_EXT, "npz_only"
    return LEGACY_EXTS, "legacy"


# ═══════════════════════════════════════════════════════════════════════════════
#  Manifest loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_manifest(path: Path) -> Dict[int, List[str]]:
    """Load the frozen eval manifest written by exp7_final_comparison.py."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    manifest = {int(k): v for k, v in raw.items()}
    total = sum(len(v) for v in manifest.values())
    print(f"[RF_EVAL] Loaded manifest: {path}")
    print(f"[RF_EVAL]   BERs: {sorted(manifest.keys())}  total files: {total}")
    for ber in sorted(manifest.keys()):
        print(f"[RF_EVAL]   BER{ber}: {len(manifest[ber])} files")
    return manifest


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading helpers  (identical logic to exp7_final_comparison.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _require_repo():
    if load_one_pair_by_paths is None:
        raise ImportError(f"data_processing.loader import failed: {_LOAD_ERR}")
    if tf is None:
        raise ImportError("TensorFlow is required.")
    if tensor_to_float is None:
        raise ImportError(f"data_processing.bit_utils import failed: {_TENSOR_ERR}")


def _sanitize_floats(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, copy=False)


def _is_ndarray_like(x: Any) -> bool:
    return isinstance(x, np.ndarray) or (tf is not None and tf.is_tensor(x))


def _is_pair_like(x: Any) -> bool:
    return isinstance(x, (tuple, list)) and len(x) == 2


def _normalize_loader_return(ret: Any) -> Tuple[np.ndarray, np.ndarray, Any]:
    meta = None
    if _is_pair_like(ret) and _is_ndarray_like(ret[0]) and _is_ndarray_like(ret[1]):
        return ret[0], ret[1], meta
    if isinstance(ret, (tuple, list)):
        L = len(ret)
        if L >= 1 and _is_pair_like(ret[0]):
            a0 = ret[0]
            if _is_ndarray_like(a0[0]) and _is_ndarray_like(a0[1]):
                X, Y = a0[0], a0[1]
                meta = ret[1:] if L > 1 else None
                if isinstance(meta, tuple) and len(meta) == 1:
                    meta = meta[0]
                return X, Y, meta
        if L >= 2 and _is_ndarray_like(ret[0]) and _is_ndarray_like(ret[1]):
            X, Y = ret[0], ret[1]
            meta = ret[2:] if L > 2 else None
            if isinstance(meta, tuple) and len(meta) == 1:
                meta = meta[0]
            return X, Y, meta
        if L == 1 and _is_pair_like(ret[0]) and _is_ndarray_like(ret[0][0]) and _is_ndarray_like(ret[0][1]):
            return ret[0][0], ret[0][1], None
    raise RuntimeError(
        f"Could not normalize loader return.\nType={type(ret)}\nRepr={repr(ret)[:500]}"
    )


def _clean_from_npz(npz_path: str, clean_dir: str) -> Optional[str]:
    """Try to resolve the paired clean CSV path from the NPZ metadata."""
    try:
        z = np.load(npz_path, allow_pickle=True)
        if "source_clean_csv" in z.files:
            src = z["source_clean_csv"]
            if isinstance(src, np.ndarray):
                src = src.tolist()
            src = str(src)
            if os.path.isfile(src):
                return src
            base = os.path.basename(src)
            cd = os.path.abspath(clean_dir)
            maybe = os.path.join(cd, "clean_csv")
            if os.path.isdir(maybe):
                cd = maybe
            cand = os.path.join(cd, base)
            if os.path.isfile(cand):
                return cand
    except Exception:
        pass
    return None


def _load_pair(noise_path: str, clean_dir: str, receptive_field: int) -> Tuple[np.ndarray, np.ndarray]:
    _require_repo()
    clean_path = _clean_from_npz(noise_path, clean_dir) if noise_path.endswith(".npz") else None
    # Newer NumPy defaults allow_pickle=False, but the repo's loader (and many
    # .npz files containing object arrays) requires allow_pickle=True.  We
    # monkeypatch np.load for the duration of this call so the repo code picks
    # it up without needing modification.
    _orig_load = np.load
    try:
        np.load = lambda *a, **kw: _orig_load(*a, **{**{"allow_pickle": True}, **kw})
        ret = load_one_pair_by_paths(noise_path, clean_path, receptive_field)
    finally:
        np.load = _orig_load
    X, Y, _ = _normalize_loader_return(ret)
    if tf is not None:
        if tf.is_tensor(X): X = X.numpy()
        if tf.is_tensor(Y): Y = Y.numpy()
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim != 3 or X.shape[-1] != 32:
        raise ValueError(f"Loaded X shape {X.shape} not (N,T,32)")
    return X, Y


# ═══════════════════════════════════════════════════════════════════════════════
#  IEEE 754 helpers
# ═══════════════════════════════════════════════════════════════════════════════

def bits_windows_to_float_series(X_bits: np.ndarray) -> np.ndarray:
    """Convert (N, T, 32) bit tensor to (N, T) float series via tensor_to_float."""
    _require_repo()
    X_bits = np.asarray(X_bits)
    N, T, _ = X_bits.shape
    flat = X_bits.reshape(-1, 32)
    f = np.asarray(tensor_to_float(tf.convert_to_tensor(flat))).reshape(N, T)
    return _sanitize_floats(f)


def decode_centers_from_bits(X_bits: np.ndarray, centers: List[int]) -> np.ndarray:
    """Extract float values at specified center positions from bit windows."""
    _require_repo()
    X_bits = np.asarray(X_bits)
    N, T, _ = X_bits.shape
    gathered = X_bits[:, centers, :].reshape(-1, 32)
    f = np.asarray(tensor_to_float(tf.convert_to_tensor(gathered))).reshape(N, len(centers))
    return _sanitize_floats(f)


def floats_to_bits32(vals: np.ndarray) -> np.ndarray:
    """
    Convert float array (N,) → bit array (N, 32), MSB first (IEEE 754 single).
    bit_00 = sign, bit_01-08 = exponent, bit_09-31 = mantissa.
    """
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)
    u32 = vals.view(np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)  # 31..0 (MSB → LSB)
    bits = ((u32[:, None] >> shifts[None, :]) & np.uint32(1)).astype(np.uint8)
    return bits  # (N, 32)


def bit_error_rate_per_position(pred_bits: np.ndarray, true_bits: np.ndarray) -> np.ndarray:
    """Compute per-bit-position error rate. Returns (32,) float64."""
    pred_bits = np.asarray(pred_bits, dtype=np.uint8).reshape(-1, 32)
    true_bits = np.asarray(true_bits, dtype=np.uint8).reshape(-1, 32)
    return (pred_bits != true_bits).astype(np.float64).mean(axis=0)  # (32,)


# ═══════════════════════════════════════════════════════════════════════════════
#  Metric helpers
# ═══════════════════════════════════════════════════════════════════════════════

def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    pred = _sanitize_floats(pred)
    true = _sanitize_floats(true)
    d = pred - true
    return float(np.sqrt(np.mean(d * d)))


def _trimmed_rmse(vals: List[float], pct: float = 0.05) -> float:
    """RMSE after trimming the top/bottom pct fraction of values."""
    a = np.array([v for v in vals if np.isfinite(v)])
    if len(a) == 0:
        return float("nan")
    lo, hi = np.percentile(a, [pct * 100, (1 - pct) * 100])
    a = a[(a >= lo) & (a <= hi)]
    if len(a) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(a ** 2)))


def residual_summary(residuals: np.ndarray) -> Dict[str, float]:
    r = np.asarray(residuals, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {k: float("nan") for k in
                ["mean", "std", "median", "p05", "p25", "p75", "p95", "rmse", "n"]}
    return {
        "mean":   float(np.mean(r)),
        "std":    float(np.std(r, ddof=1)) if len(r) > 1 else 0.0,
        "median": float(np.median(r)),
        "p05":    float(np.percentile(r, 5)),
        "p25":    float(np.percentile(r, 25)),
        "p75":    float(np.percentile(r, 75)),
        "p95":    float(np.percentile(r, 95)),
        "rmse":   float(np.sqrt(np.mean(r ** 2))),
        "n":      int(len(r)),
    }


def _agg_per_ber(
    per_file: List[Dict],
    trim_pct: float = 0.05,
) -> List[Dict]:
    """Aggregate per-file RMSE rows into per-BER mean RMSE."""
    from collections import defaultdict
    by_ber: Dict[int, List[float]] = defaultdict(list)
    for row in per_file:
        by_ber[int(row["ber"])].append(float(row["rmse"]))

    out = []
    for ber in sorted(by_ber.keys()):
        vals = by_ber[ber]
        finite = [v for v in vals if np.isfinite(v)]
        mean_rmse = float(np.mean(finite)) if finite else float("nan")
        mean_rmse_trim = _trimmed_rmse(vals, pct=trim_pct)
        out.append({
            "method": "rf",
            "ber": ber,
            METRIC_PLAIN: mean_rmse,
            METRIC_TRIM: mean_rmse_trim,
            "n_files": len(vals),
        })
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  RF training  (identical logic to exp7_final_comparison.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _pick_noise_random(
    noise_dir: str,
    ber: int,
    noise_type: Optional[str],
    rng: np.random.RandomState,
) -> str:
    exts, _ = _prefer_npz(noise_dir)
    files = _walk_noise(noise_dir, exts)
    cand = [p for p in files if _extract_ber(os.path.basename(p)) == int(ber)]
    if not cand:
        raise FileNotFoundError(f"No files for BER{ber} under {noise_dir}")
    if noise_type:
        token = f"_{noise_type.lower().strip()}_"
        filtered = [p for p in cand if token in os.path.basename(p).lower()]
        if filtered:
            cand = filtered
    return cand[rng.randint(0, len(cand))]


def train_rf(
    noise_dir: str,
    clean_dir: str,
    train_bers: List[int],
    train_noise_types: List[str],
    max_train_windows: int,
    rf_estimators: int,
    rf_max_depth: Optional[int],
    rf_min_samples_leaf: int,
    random_state: int,
    receptive_field: int,
) -> Any:
    if RandomForestRegressor is None:
        raise ImportError("scikit-learn required for RF baseline.")
    _require_repo()

    rng = np.random.RandomState(random_state)
    X_list, Y_list = [], []
    total = 0
    T_ref = None

    for ber in train_bers:
        for nt in train_noise_types:
            if total >= max_train_windows:
                break
            try:
                p = _pick_noise_random(noise_dir, ber=ber, noise_type=nt, rng=rng)
                Xb, Yb = _load_pair(p, clean_dir, receptive_field)
                if T_ref is None:
                    T_ref = int(Xb.shape[1])
                elif int(Xb.shape[1]) != T_ref:
                    print(f"[RF_EVAL/RF]  skip (T mismatch): {os.path.basename(p)}")
                    continue
                remaining = max_train_windows - total
                take = min(len(Xb), remaining)
                if take <= 0:
                    continue
                if take < len(Xb):
                    idx = rng.choice(len(Xb), size=take, replace=False)
                    Xb, Yb = Xb[idx], Yb[idx]
                X_list.append(Xb)
                Y_list.append(Yb)
                total += take
                print(f"[RF_EVAL/RF]  train add: {os.path.basename(p)} BER{ber}/{nt} "
                      f"windows={take} total={total}")
            except Exception as e:
                print(f"[RF_EVAL/RF]  train skip: {e}")

    if total == 0:
        raise RuntimeError("RF: assembled 0 training windows.")

    Xtr = np.concatenate(X_list, axis=0)
    Ytr = np.concatenate(Y_list, axis=0)
    T = int(Xtr.shape[1])
    center = T // 2

    Xf = bits_windows_to_float_series(Xtr)           # (N, T)
    y  = decode_centers_from_bits(Ytr, [center]).reshape(-1)  # (N,)

    model = RandomForestRegressor(
        n_estimators=rf_estimators,
        max_depth=rf_max_depth,
        min_samples_leaf=rf_min_samples_leaf,
        n_jobs=-1,
        random_state=random_state,
    )
    print(f"[RF_EVAL/RF]  fitting RF: windows={len(Xf)} T={T} center={center} "
          f"estimators={rf_estimators} max_depth={rf_max_depth}")
    model.fit(Xf, y)
    model._exp7_center = center
    model._exp7_T = T
    return model


def save_rf_model(model: Any, out_dir: Path) -> Path:
    if _joblib is None:
        raise ImportError("joblib required (pip install joblib).")
    path = out_dir / "rf_model.joblib"
    _joblib.dump(model, path)
    print(f"[RF_EVAL/RF]  Saved model: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════════
#  RF evaluation on manifest  (identical logic to exp7_final_comparison.py)
# ═══════════════════════════════════════════════════════════════════════════════

def eval_rf_on_manifest(
    model: Any,
    manifest: Dict[int, List[str]],
    clean_dir: str,
    receptive_field: int,
    trim_pct: float = 0.05,
) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[int, np.ndarray]]:
    """
    Evaluate RF on the shared manifest.

    Returns
    -------
    per_file_rows  : one row per (ber, file)
    per_ber_rows   : aggregated RMSE per BER
    residual_rows  : residual stats per (ber, file)
    ber_bit_errors : {ber: (32,) float64}
    """
    center = int(model._exp7_center)
    per_file: List[Dict] = []
    residual_rows: List[Dict] = []

    ber_residuals:  Dict[int, List[float]]     = {}
    ber_pred_bits:  Dict[int, List[np.ndarray]] = {}
    ber_true_bits:  Dict[int, List[np.ndarray]] = {}

    for ber, files in sorted(manifest.items()):
        n_ok = 0
        for p in files:
            try:
                Xb, Yb = _load_pair(p, clean_dir, receptive_field)
                T = int(Xb.shape[1])
                Xf = bits_windows_to_float_series(Xb)  # (N, T)

                y_pred = model.predict(Xf).reshape(-1).astype(np.float32)
                y_true = decode_centers_from_bits(Yb, [center]).reshape(-1).astype(np.float32)

                val = rmse(y_pred, y_true)
                residuals = (y_pred - y_true).astype(np.float64)

                pred_bits = floats_to_bits32(y_pred)  # (N, 32)
                true_bits = floats_to_bits32(y_true)  # (N, 32)

                per_file.append({
                    "method": "rf",
                    "ber": int(ber),
                    "file": os.path.basename(p),
                    "rmse": float(val),
                    "n_windows": int(Xb.shape[0]),
                    "T": int(T),
                })

                rs = residual_summary(residuals)
                residual_rows.append({
                    "method": "rf",
                    "ber": int(ber),
                    "file": os.path.basename(p),
                    **{k: f"{v:.8g}" for k, v in rs.items()},
                })

                ber_residuals.setdefault(int(ber), []).extend(residuals.tolist())
                ber_pred_bits.setdefault(int(ber), []).append(pred_bits)
                ber_true_bits.setdefault(int(ber), []).append(true_bits)

                n_ok += 1
                print(f"[RF_EVAL/RF]  eval BER{ber} {os.path.basename(p)}: "
                      f"rmse={val:.6f}  n={len(y_pred)}")
            except Exception as e:
                print(f"[RF_EVAL/RF]  eval error {os.path.basename(p)}: {e}")

        print(f"[RF_EVAL/RF]  BER{ber} done: {n_ok}/{len(files)} files succeeded")

    per_ber = _agg_per_ber(per_file, trim_pct=trim_pct)

    ber_bit_errors: Dict[int, np.ndarray] = {}
    for ber in sorted(ber_pred_bits.keys()):
        pb = np.concatenate(ber_pred_bits[ber], axis=0)
        tb = np.concatenate(ber_true_bits[ber], axis=0)
        ber_bit_errors[ber] = bit_error_rate_per_position(pb, tb)

    return per_file, per_ber, residual_rows, ber_bit_errors


# ═══════════════════════════════════════════════════════════════════════════════
#  CSV writers  (same schema as exp7_final_comparison.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"[RF_EVAL] Saved: {path}")


def write_bit_error_rate_csv(
    ber_bit_errors: Dict[int, np.ndarray],
    path: Path,
    method: str = "rf",
) -> None:
    fieldnames = ["method", "ber"] + BIT_NAMES
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for ber in sorted(ber_bit_errors.keys()):
            row: Dict[str, Any] = {"method": method, "ber": ber}
            for i, name in enumerate(BIT_NAMES):
                row[name] = f"{ber_bit_errors[ber][i]:.8f}"
            w.writerow(row)
    print(f"[RF_EVAL] Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Global summary aggregation  (mirrors exp7_final_comparison.py logic)
# ═══════════════════════════════════════════════════════════════════════════════

def write_all_runs_csv(out_root: Path, all_rows: List[Dict]) -> Path:
    p = out_root / "exp7_rf_all_runs.csv"
    _write_csv(p, ["method", "rep", "seed", "ber", METRIC_PLAIN, METRIC_TRIM], all_rows)
    return p


def write_summary_by_method_ber(out_root: Path, all_rows: List[Dict]) -> Path:
    """Per-(method, BER) mean ± std over repeats."""
    from collections import defaultdict
    groups: Dict[Tuple, List] = defaultdict(list)
    for row in all_rows:
        key = (row["method"], int(row["ber"]))
        groups[key].append(row)

    out = []
    for (method, ber) in sorted(groups.keys()):
        rows = groups[(method, ber)]
        plains = [r[METRIC_PLAIN] for r in rows]
        trims  = [r[METRIC_TRIM]  for r in rows]
        out.append({
            "method": method, "ber": ber,
            "mean_rmse":      float(np.mean(plains)),
            "std_rmse":       float(np.std(plains, ddof=1)) if len(plains) > 1 else 0.0,
            "mean_rmse_trim5": float(np.mean(trims)),
            "std_rmse_trim5":  float(np.std(trims,  ddof=1)) if len(trims)  > 1 else 0.0,
            "n_repeats": len(rows),
        })

    p = out_root / "exp7_rf_summary_by_method_ber.csv"
    _write_csv(p, ["method", "ber", "mean_rmse", "std_rmse",
                   "mean_rmse_trim5", "std_rmse_trim5", "n_repeats"], out)
    return p


def write_summary_by_method(out_root: Path, all_rows: List[Dict]) -> Path:
    """Per-method mean ± std collapsed across all BERs."""
    from collections import defaultdict
    groups: Dict[str, List] = defaultdict(list)
    for row in all_rows:
        groups[row["method"]].append(row)

    out = []
    for method in sorted(groups.keys()):
        rows = groups[method]
        plains = [r[METRIC_PLAIN] for r in rows]
        trims  = [r[METRIC_TRIM]  for r in rows]
        out.append({
            "method": method,
            "mean_rmse":       float(np.mean(plains)),
            "std_rmse":        float(np.std(plains,  ddof=1)) if len(plains) > 1 else 0.0,
            "mean_rmse_trim5": float(np.mean(trims)),
            "std_rmse_trim5":  float(np.std(trims,   ddof=1)) if len(trims)  > 1 else 0.0,
            "n_rows": len(rows),
        })

    p = out_root / "exp7_rf_summary_by_method.csv"
    _write_csv(p, ["method", "mean_rmse", "std_rmse",
                   "mean_rmse_trim5", "std_rmse_trim5", "n_rows"], out)
    return p


def write_global_bit_error_rates(
    out_root: Path,
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]],
) -> Path:
    """
    Average bit error rates across repeats.
    all_ber_bit_errors[method][ber] = list of (32,) arrays, one per repeat.
    """
    fieldnames = ["method", "ber"] + BIT_NAMES
    p = out_root / "exp7_rf_bit_error_rates.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for method in sorted(all_ber_bit_errors.keys()):
            for ber in sorted(all_ber_bit_errors[method].keys()):
                arrays = all_ber_bit_errors[method][ber]
                mean_errors = np.mean(np.stack(arrays, axis=0), axis=0)  # (32,)
                row: Dict[str, Any] = {"method": method, "ber": ber}
                for i, name in enumerate(BIT_NAMES):
                    row[name] = f"{mean_errors[i]:.8f}"
                w.writerow(row)
    print(f"[RF_EVAL] Saved: {p}")
    return p


def write_global_residual_summary(
    out_root: Path,
    all_residual_rows: Dict[str, List[Dict]],
) -> Path:
    """
    Aggregate residual stats per (method, BER) across all files and repeats.
    """
    from collections import defaultdict

    # Pool raw residuals per (method, ber) — we stored residual_rows which have
    # summary stats per file; to re-aggregate we need to weight by n.
    # Since we don't have the raw arrays at this point, recompute representative
    # stats from the stored per-file summaries using the mean of means / pooled std.

    # Group by (method, ber)
    groups: Dict[Tuple, List[Dict]] = defaultdict(list)
    for method, rows in all_residual_rows.items():
        for row in rows:
            groups[(method, int(row["ber"]))].append(row)

    out = []
    for (method, ber) in sorted(groups.keys()):
        rows = groups[(method, ber)]
        # Weight each file's stats by its n (number of windows)
        ns      = [float(r["n"])    for r in rows]
        means   = [float(r["mean"]) for r in rows]
        stds    = [float(r["std"])  for r in rows]
        rmses   = [float(r["rmse"]) for r in rows]
        p05s    = [float(r["p05"])  for r in rows]
        p25s    = [float(r["p25"])  for r in rows]
        p75s    = [float(r["p75"])  for r in rows]
        p95s    = [float(r["p95"])  for r in rows]

        total_n = sum(ns) if ns else 1.0

        def wavg(vals):
            return float(np.average(vals, weights=ns)) if ns else float("nan")

        out.append({
            "method": method, "ber": ber,
            "mean":  wavg(means),
            "std":   wavg(stds),
            "p05":   wavg(p05s),
            "p25":   wavg(p25s),
            "p75":   wavg(p75s),
            "p95":   wavg(p95s),
            "rmse":  wavg(rmses),
        })

    p = out_root / "exp7_rf_residual_summary.csv"
    _write_csv(p, ["method", "ber", "mean", "std", "p05", "p25", "p75", "p95", "rmse"], out)
    return p


# ═══════════════════════════════════════════════════════════════════════════════
#  Human-readable summary text  (matches exp7_summary.txt formatting)
# ═══════════════════════════════════════════════════════════════════════════════

def _safe(v, fmt=".6f"):
    try:
        return format(float(v), fmt)
    except Exception:
        return str(v)


def build_summary_text(
    all_rows: List[Dict],
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]],
    all_residual_rows: Dict[str, List[Dict]],
    repeats: int,
    seed: int,
    eval_bers: List[int],
) -> str:
    from collections import defaultdict
    lines = []
    sep = "=" * 76
    dash = "-" * 76

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines += [
        sep,
        "EXP7 RF BASELINE RESULTS SUMMARY",
        f"Generated: {now}",
        f"Repeats: {repeats}  |  Seed: {seed}  |  BERs evaluated: {eval_bers}",
        sep,
        "",
    ]

    # ── Section 1: RMSE ───────────────────────────────────────────────────────
    lines += [
        "SECTION 1: RMSE (mean ± std over repeats)",
        dash,
        f"{'Method':<16} {'BER':>5}  {'mean_rmse':>14}  {'±':>10}  {'mean_rmse_trim5':>16}  {'±':>10}",
        dash,
    ]

    # Group all_rows by (method, ber)
    grp: Dict[Tuple, List] = defaultdict(list)
    for row in all_rows:
        grp[(row["method"], int(row["ber"]))].append(row)

    for ber in sorted(eval_bers):
        rows = grp.get(("rf", ber), [])
        if not rows:
            continue
        plains = [float(r[METRIC_PLAIN]) for r in rows]
        trims  = [float(r[METRIC_TRIM])  for r in rows]
        mean_p = np.mean(plains); std_p = np.std(plains, ddof=1) if len(plains) > 1 else 0.0
        mean_t = np.mean(trims);  std_t = np.std(trims,  ddof=1) if len(trims)  > 1 else 0.0
        lines.append(
            f"{'rf':<16} {ber:>5}  {mean_p:>14.6f}  {std_p:>10.6f}  {mean_t:>16.6f}  {std_t:>10.6f}"
        )

    lines += ["", ""]

    # ── Section 2: Residual distribution ─────────────────────────────────────
    lines += [
        "SECTION 2: Residual Distribution (pred - true, aggregated over reps)",
        dash,
        f"{'Method':<16} {'BER':>5}  {'mean':>10}  {'std':>10}  {'p05':>10}  {'p25':>10}  {'p75':>10}  {'p95':>10}  {'rmse':>10}",
        dash,
    ]

    # Build weighted aggregate residual stats per (method, ber)
    res_grp: Dict[Tuple, List[Dict]] = defaultdict(list)
    for method, rows in all_residual_rows.items():
        for row in rows:
            res_grp[(method, int(row["ber"]))].append(row)

    for ber in sorted(eval_bers):
        rows = res_grp.get(("rf", ber), [])
        if not rows:
            continue
        ns   = [float(r["n"])    for r in rows]
        def wavg(key): return float(np.average([float(r[key]) for r in rows], weights=ns))
        lines.append(
            f"{'rf':<16} {ber:>5}  {wavg('mean'):>10.4f}  {wavg('std'):>10.4f}  "
            f"{wavg('p05'):>10.4f}  {wavg('p25'):>10.4f}  {wavg('p75'):>10.4f}  "
            f"{wavg('p95'):>10.4f}  {wavg('rmse'):>10.4f}"
        )

    lines += ["", ""]

    # ── Section 3: BER groups ─────────────────────────────────────────────────
    lines += [
        "SECTION 3: Bit-Error Rates by IEEE 754 Group (mean over reps)",
        dash,
        "  bit_00=sign  |  bit_01-08=exponent  |  bit_09-31=mantissa",
        "",
        f"{'Method':<16} {'BER':>5}  {'sign_BER':>10}  {'exp_BER':>10}  {'mantissa_BER':>14}  {'overall_BER':>12}",
        dash,
    ]

    for ber in sorted(eval_bers):
        arrays = all_ber_bit_errors.get("rf", {}).get(ber, [])
        if not arrays:
            continue
        mean_err = np.mean(np.stack(arrays, axis=0), axis=0)  # (32,)
        sign_ber     = float(mean_err[0])
        exp_ber      = float(np.mean(mean_err[1:9]))
        mantissa_ber = float(np.mean(mean_err[9:]))
        overall_ber  = float(np.mean(mean_err))
        lines.append(
            f"{'rf':<16} {ber:>5}  {sign_ber:>10.6f}  {exp_ber:>10.6f}  "
            f"{mantissa_ber:>14.6f}  {overall_ber:>12.6f}"
        )

    lines += ["", ""]

    # ── Section 4: Full 32-bit table ─────────────────────────────────────────
    lines += [
        "SECTION 4: Full 32-Bit Error Rate Table (mean over reps)",
        dash,
        "  Layout: [sign][exp x8][mantissa x23]  (bit_00=MSB)",
        "",
        "  Method: RF",
        "  BER | S EEEEEEEE MMMMMMMMMMMMMMMMMMMMMMM",
        "  " + "-" * 155,
    ]

    for ber in sorted(eval_bers):
        arrays = all_ber_bit_errors.get("rf", {}).get(ber, [])
        if not arrays:
            continue
        mean_err = np.mean(np.stack(arrays, axis=0), axis=0)  # (32,)
        bits_str = " ".join(f"{mean_err[i]:.4f}" for i in range(32))
        lines.append(f"  {ber:>3} | {bits_str}")

    lines += ["", sep, "END OF SUMMARY", sep, ""]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Exp7 RF-only evaluation against a frozen eval manifest."
    )
    # ── required ──
    p.add_argument("--manifest",   required=True,
                   help="Path to eval_manifest.json written by exp7_final_comparison.py")
    p.add_argument("--noise_dir",  required=True,
                   help="Root directory of noisy .npz files (for RF training)")
    p.add_argument("--clean_dir",  required=True,
                   help="Root directory of clean CSV/npz files")
    p.add_argument("--out_root",   required=True,
                   help="Output root (rf/ subdirs and summary CSVs go here)")

    # ── experiment control ──
    p.add_argument("--seed",       type=int, default=1337)
    p.add_argument("--repeats",    type=int, default=5,
                   help="Number of independent RF repeats")

    # ── RF hyperparameters (match original exp7 defaults) ──
    p.add_argument("--rf_estimators",      type=int, default=100)
    p.add_argument("--rf_max_depth",       type=int, default=None)
    p.add_argument("--rf_min_samples_leaf",type=int, default=1)
    p.add_argument("--max_train_windows",  type=int, default=512,
                   help="Max windows to assemble for RF training")
    p.add_argument("--receptive_field",    type=int, default=257,
                   help="Receptive field T (must match the manifest's model)")

    # ── training data selection ──
    p.add_argument("--train_bers", type=int, nargs="+", default=[10, 20, 30, 40],
                   help="BERs to sample training data from")
    p.add_argument("--train_noise_types", nargs="+",
                   default=["burst", "mixed", "uniform"],
                   help="Noise type tokens to include in training file search")

    # ── eval options ──
    p.add_argument("--skip_train", action="store_true",
                   help="Skip training; load existing rf_model.joblib from each rep dir")
    p.add_argument("--trim_pct",   type=float, default=0.05,
                   help="Trim fraction for trimmed RMSE (default 5%%)")

    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_total = time.time()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # ── Load manifest ─────────────────────────────────────────────────────────
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)
    eval_bers = sorted(manifest.keys())

    print(f"\n[RF_EVAL] {'='*30} RF BASELINE {'='*30}")
    print(f"[RF_EVAL] out_root   : {out_root}")
    print(f"[RF_EVAL] manifest   : {manifest_path}")
    print(f"[RF_EVAL] repeats    : {args.repeats}")
    print(f"[RF_EVAL] seed       : {args.seed}")
    print(f"[RF_EVAL] eval_bers  : {eval_bers}")
    print(f"[RF_EVAL] receptive_field: {args.receptive_field}")
    print(f"[RF_EVAL] RF params  : estimators={args.rf_estimators} "
          f"max_depth={args.rf_max_depth} min_samples_leaf={args.rf_min_samples_leaf}")

    # ── Accumulators ─────────────────────────────────────────────────────────
    all_rows:          List[Dict]                             = []
    all_residual_rows: Dict[str, List[Dict]]                  = {"rf": []}
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]] = {"rf": {}}

    # ── Repeat loop ───────────────────────────────────────────────────────────
    for rep in range(args.repeats):
        rep_seed = args.seed + rep
        print(f"\n[RF_EVAL] --- Repeat {rep+1}/{args.repeats}  seed={rep_seed} ---")
        t0 = time.time()

        rf_out = out_root / "rf" / f"rep{rep}"
        rf_out.mkdir(parents=True, exist_ok=True)

        # ── Train or load ──────────────────────────────────────────────────
        if args.skip_train:
            model_path = rf_out / "rf_model.joblib"
            if not model_path.exists():
                print(f"[RF_EVAL] --skip_train: no model at {model_path}, skipping rep {rep}.")
                continue
            if _joblib is None:
                raise ImportError("joblib required to load RF model.")
            model = _joblib.load(model_path)
            print(f"[RF_EVAL] Loaded existing model: {model_path}")
        else:
            np.random.seed(rep_seed)
            try:
                model = train_rf(
                    noise_dir=args.noise_dir,
                    clean_dir=args.clean_dir,
                    train_bers=args.train_bers,
                    train_noise_types=args.train_noise_types,
                    max_train_windows=args.max_train_windows,
                    rf_estimators=args.rf_estimators,
                    rf_max_depth=args.rf_max_depth,
                    rf_min_samples_leaf=args.rf_min_samples_leaf,
                    random_state=rep_seed,
                    receptive_field=args.receptive_field,
                )
            except Exception as e:
                print(f"[RF_EVAL] ERROR training rep {rep}: {e}")
                import traceback; traceback.print_exc()
                continue

            try:
                save_rf_model(model, rf_out)
            except Exception as e:
                print(f"[RF_EVAL] WARNING: could not serialize model: {e}")

        # ── Evaluate on manifest ───────────────────────────────────────────
        try:
            per_file, per_ber, residual_rows, ber_bit_errors = eval_rf_on_manifest(
                model=model,
                manifest=manifest,
                clean_dir=args.clean_dir,
                receptive_field=args.receptive_field,
                trim_pct=args.trim_pct,
            )
        except Exception as e:
            print(f"[RF_EVAL] ERROR evaluating rep {rep}: {e}")
            import traceback; traceback.print_exc()
            continue

        # ── Per-rep CSVs ───────────────────────────────────────────────────
        _write_csv(
            rf_out / "eval_per_file.csv",
            ["method", "ber", "file", "rmse", "n_windows", "T"],
            per_file,
        )
        _write_csv(
            rf_out / "eval_per_ber.csv",
            ["method", "ber", METRIC_PLAIN, METRIC_TRIM, "n_files"],
            per_ber,
        )
        _write_csv(
            rf_out / "residuals_per_file.csv",
            ["method", "ber", "file", "mean", "std", "median",
             "p05", "p25", "p75", "p95", "rmse", "n"],
            residual_rows,
        )
        write_bit_error_rate_csv(
            ber_bit_errors,
            rf_out / "bit_error_rate_per_ber.csv",
            method="rf",
        )

        # ── Log per-rep RMSE ───────────────────────────────────────────────
        print(f"\n[RF_EVAL] rep {rep+1} RMSE summary:")
        for row in per_ber:
            print(f"  BER{row['ber']:>3}  mean_rmse={row[METRIC_PLAIN]:.6f}  "
                  f"mean_rmse_trim5={row[METRIC_TRIM]:.6f}  n_files={row['n_files']}")

        elapsed = time.time() - t0
        print(f"[RF_EVAL] rep {rep+1} done  elapsed={elapsed/60:.1f}m")

        # ── Accumulate ─────────────────────────────────────────────────────
        for row in per_ber:
            all_rows.append({
                "method": "rf", "rep": rep, "seed": rep_seed,
                "ber": row["ber"],
                METRIC_PLAIN: row[METRIC_PLAIN],
                METRIC_TRIM:  row[METRIC_TRIM],
            })
        all_residual_rows["rf"].extend(residual_rows)
        for ber, errors in ber_bit_errors.items():
            all_ber_bit_errors["rf"].setdefault(ber, []).append(errors)

    # ── Global CSVs ───────────────────────────────────────────────────────────
    if not all_rows:
        print("\n[RF_EVAL] WARNING: no results collected. Check errors above.")
        return 1

    write_all_runs_csv(out_root, all_rows)
    write_summary_by_method_ber(out_root, all_rows)
    write_summary_by_method(out_root, all_rows)
    write_global_bit_error_rates(out_root, all_ber_bit_errors)
    write_global_residual_summary(out_root, all_residual_rows)

    # ── Plain-text summary ────────────────────────────────────────────────────
    summary_txt = build_summary_text(
        all_rows=all_rows,
        all_ber_bit_errors=all_ber_bit_errors,
        all_residual_rows=all_residual_rows,
        repeats=args.repeats,
        seed=args.seed,
        eval_bers=eval_bers,
    )
    txt_path = out_root / "exp7_rf_summary.txt"
    txt_path.write_text(summary_txt, encoding="utf-8")
    print(f"\n[RF_EVAL] Saved: {txt_path}")
    print("\n")
    print(summary_txt)

    elapsed_total = time.time() - t_total
    print(f"\n[RF_EVAL] DONE — total elapsed: {elapsed_total/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())