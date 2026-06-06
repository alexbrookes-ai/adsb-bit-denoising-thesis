#!/usr/bin/env python3
"""
experiments/exp7_final_comparison.py
----------------------------------------------------------------------
EXP7: Final apples-to-apples comparison of RF baselines vs. MLP decoder model.

Motivation
----------
Previous experiments evaluated baselines (baselines.py) and the final model
(exp6_decoders_revisited.py) on independently sampled eval sets, making direct
comparison invalid. This script fixes that by:

  1. Building a SINGLE shared frozen eval manifest (files x BER) once, using a
     deterministic seed, before any training begins.
  2. Training N_REPEATS independent RF models (non-deterministic file pick,
     same as baselines.py) and evaluating each on the shared manifest.
  3. Training N_REPEATS independent MLP-decoder models via exp_runner.py
     (same CNN backbone as exp6: depth=5, filters=[32,64,128,256,256], z=256)
     and evaluating each on the shared manifest via a post-hoc inference pass
     (Option B: exp7 owns all comparative analysis).
  4. Reporting per-BER mean RMSE, residual distributions, and per-bit-position
     error rates in unified tables and a clean human-readable summary.

Fixed architecture (mirrors exp6 best config)
---------------------------------------------
  encoder:     CNN, depth=5, strides=[2,2,2,2,1], filters=[32,64,128,256,256]
  latent:      z_dim=256
  decoder:     MLP
  input shape: (receptive_field=33, 32)

New outputs (beyond original exp7)
------------------------------------
  Serialized models:
    rf/rep{i}/rf_model.joblib          – pickled RF model
    custom_model/rep{i}/mlp_weights.h5          – best MLP weights (symlink or copy)

  Per-rep analysis (RF and custom_model):
    {method}/rep{i}/
      residuals_per_file.csv           – per-file residual summary stats
      residuals_histogram.csv          – binned residual histogram (pooled)
      bit_error_rate_per_ber.csv       – (n_bers x 32) bit-position error rates

  Global outputs:
    exp7_all_runs.csv                  – one row per (method, rep, ber)
    exp7_summary_by_method_ber.csv     – mean±std per (method, ber)
    exp7_summary_by_method.csv         – mean±std collapsed across BERs
    exp7_bit_error_rates.csv           – bit error rates: method, ber, bit_00..bit_31
    exp7_residual_summary.csv          – residual stats: method, ber, mean/std/p5/p25/p75/p95
    exp7_summary.txt                   – human-readable plain-text summary
    exp7_summary.md                    – markdown summary (thesis-ready)

IEEE 754 bit layout (bit_00 = MSB):
  bit_00           : sign
  bit_01..bit_08   : exponent (8 bits)
  bit_09..bit_31   : mantissa (23 bits)

Usage
-----
# Smoke test (fast)
python3 experiments/exp7_final_comparison.py \\
  --base_yaml experiments/configs/cnn.yaml \\
  --noise_dir data/Train_Validation \\
  --clean_dir data/clean \\
  --out_root results/exp7/smoke \\
  --seed 1337 --repeats 1 --gpus 0 \\
  --eval_n_per_ber 5 \\
  --max_train_windows 128 \\
  -- \\
    --epochs 2 \\
    --max_train_windows 128 \\
    --train_files_per_ber 2 \\
    --val_files_per_ber 1 \\
    --eval_n_per_ber 5

# Full run (thesis)
TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \\
python3 experiments/exp7_final_comparison.py \\
  --base_yaml experiments/configs/cnn.yaml \\
  --noise_dir data/Train_Validation \\
  --clean_dir data/clean \\
  --out_root results/exp7/final \\
  --seed 1337 --repeats 5 --gpus 0 \\
  --eval_n_per_ber 100 \\
  --max_train_windows 256 \\
  -- \\
    --epochs 5000 \\
    --batch_size 32 \\
    --max_train_windows 512 \\
    --train_files_per_ber 32 \\
    --val_files_per_ber 16 \\
    --eval_n_per_ber 100 \\
    --early_stop_patience 100
----------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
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
except Exception as e:
    load_one_pair_by_paths = None
    _LOAD_ERR = e

try:
    from data_processing.bit_utils import tensor_to_float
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



RUNNER_PATH = Path("experiments/exp_runner.py")
RUNNER_CONFIG_FLAG = "--config"
RUNNER_OVERRIDE_FLAG = "--config_override"
EVAL_CSV_NAME = "eval_per_ber.csv"
METRIC_TRIM = "mean_rmse_trim5"
METRIC_PLAIN = "mean_rmse"

# ── method label for the custom CNN+MLP model ──────────────────────────────────
CUSTOM_MODEL_LABEL = "custom_model"

# ── fixed backbone (mirrors exp6 best config) ──────────────────────────────────
FIXED_CNN_DEPTH = 5
FIXED_CNN_FILTERS = [32, 64, 128, 256, 256]
FIXED_CNN_STRIDES = [2, 2, 2, 2, 1]
FIXED_Z_DIM = 256
FIXED_DECODER = "mlp"
FIXED_RECEPTIVE_FIELD = 257          # confirmed from runner log: T=257
FIXED_INPUT_SHAPE = (FIXED_RECEPTIVE_FIELD, 32)   # (257, 32)

# ── IEEE 754 bit-position metadata ────────────────────────────────────────────
# bit_00 = MSB (sign), bit_01–bit_08 = exponent, bit_09–bit_31 = mantissa
BIT_NAMES = [f"bit_{i:02d}" for i in range(32)]
BIT_GROUPS = (
    ["bit_00"],                                           # sign
    [f"bit_{i:02d}" for i in range(1, 9)],               # exponent
    [f"bit_{i:02d}" for i in range(9, 32)],              # mantissa
)
BIT_GROUP_LABELS = ["sign", "exponent", "mantissa"]

# ── file discovery ─────────────────────────────────────────────────────────────
BER_TOKEN_RE = re.compile(r"BER(\d{1,3})(?=[^/]*$)")
NPZ_EXT = (".npz",)
LEGACY_EXTS = (".gv", ".csv.gz", ".csv", ".gz")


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


# ── shared eval manifest ───────────────────────────────────────────────────────

def build_eval_manifest(
    noise_dir: str,
    eval_bers: List[int],
    eval_n_per_ber: int,
    seed: int,
) -> Dict[int, List[str]]:
    exts, _ = _prefer_npz(noise_dir)
    all_files = _walk_noise(noise_dir, exts)

    by_ber: Dict[int, List[str]] = {}
    eval_bers_set = {int(b) for b in eval_bers}
    for p in all_files:
        b = _extract_ber(os.path.basename(p))
        if b is None or int(b) not in eval_bers_set:
            continue
        by_ber.setdefault(int(b), []).append(p)
    for b in by_ber:
        by_ber[b].sort()

    manifest: Dict[int, List[str]] = {}
    for b in eval_bers:
        b = int(b)
        files = by_ber.get(b, [])
        if not files:
            manifest[b] = []
            continue
        rng = np.random.RandomState(int(seed) ^ (b * 1009))
        n = min(int(eval_n_per_ber), len(files))
        idx = rng.choice(len(files), size=n, replace=False)
        manifest[b] = [files[i] for i in sorted(idx)]

    return manifest


def save_manifest(manifest: Dict[int, List[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in manifest.items()}, f, indent=2)
    print(f"[EXP7] Saved eval manifest: {path}  "
          f"({sum(len(v) for v in manifest.values())} files total)")


def load_manifest(path: Path) -> Dict[int, List[str]]:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


# ── data loading helpers ───────────────────────────────────────────────────────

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


def bits_windows_to_float_series(X_bits: np.ndarray) -> np.ndarray:
    _require_repo()
    X_bits = np.asarray(X_bits)
    N, T, _ = X_bits.shape
    flat = X_bits.reshape(-1, 32)
    f = np.asarray(tensor_to_float(tf.convert_to_tensor(flat))).reshape(N, T)
    return _sanitize_floats(f)


def decode_centers_from_bits(X_bits: np.ndarray, centers: List[int]) -> np.ndarray:
    _require_repo()
    X_bits = np.asarray(X_bits)
    N, T, _ = X_bits.shape
    gathered = X_bits[:, centers, :].reshape(-1, 32)
    f = np.asarray(tensor_to_float(tf.convert_to_tensor(gathered))).reshape(N, len(centers))
    return _sanitize_floats(f)


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    pred = _sanitize_floats(pred)
    true = _sanitize_floats(true)
    d = pred - true
    return float(np.sqrt(np.mean(d * d)))


def _rf_features(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _load_pair(noise_path: str, clean_dir: str, rf: int) -> Tuple[np.ndarray, np.ndarray]:
    _require_repo()  # <-- add this line

    clean_path = _clean_from_npz(noise_path, clean_dir) if noise_path.endswith(".npz") else None
    ret = load_one_pair_by_paths(noise_path, clean_path, rf)
    X, Y, _ = _normalize_loader_return(ret)
    if tf is not None:
        if tf.is_tensor(X):
            X = X.numpy()
        if tf.is_tensor(Y):
            Y = Y.numpy()
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim != 3 or X.shape[-1] != 32:
        raise ValueError(f"Loaded X shape {X.shape} not (N,T,32)")
    return X, Y


# ── IEEE 754 encoding/decoding helpers ────────────────────────────────────────

def floats_to_bits32(vals: np.ndarray) -> np.ndarray:
    """
    Convert float array of shape (N,) to bit array of shape (N, 32), MSB first.
    Uses IEEE 754 single-precision reinterpretation.
    """
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)
    u32 = vals.view(np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)   # 31..0 (MSB -> LSB)
    bits = ((u32[:, None] >> shifts[None, :]) & np.uint32(1)).astype(np.uint8)
    return bits   # (N, 32)


def bits32_to_floats(bits: np.ndarray) -> np.ndarray:
    """
    Convert bit array (N, 32) MSB-first back to float32.
    """
    bits = np.asarray(bits, dtype=np.uint32).reshape(-1, 32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    u32 = np.bitwise_or.reduce(bits << shifts[None, :], axis=1).astype(np.uint32)
    return u32.view(np.float32)


def bit_error_rate_per_position(
    pred_bits: np.ndarray,
    true_bits: np.ndarray,
) -> np.ndarray:
    """
    Compute per-bit-position error rate.

    Parameters
    ----------
    pred_bits : (N, 32) uint8
    true_bits : (N, 32) uint8

    Returns
    -------
    ber_per_bit : (32,) float64  — fraction of windows where bit i is wrong
    """
    pred_bits = np.asarray(pred_bits, dtype=np.uint8).reshape(-1, 32)
    true_bits = np.asarray(true_bits, dtype=np.uint8).reshape(-1, 32)
    errors = (pred_bits != true_bits).astype(np.float64)
    return errors.mean(axis=0)   # (32,)


# ── residual analysis helpers ──────────────────────────────────────────────────

def residual_summary(residuals: np.ndarray) -> Dict[str, float]:
    """
    Compute distribution summary stats for a 1-D residual array (pred - true).
    """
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


def residual_histogram(
    residuals: np.ndarray,
    n_bins: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (bin_centers, counts) for a residual histogram."""
    r = np.asarray(residuals, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.zeros(n_bins), np.zeros(n_bins)
    counts, edges = np.histogram(r, bins=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, counts


# ── RF training ────────────────────────────────────────────────────────────────

def _pick_noise_random(noise_dir: str, ber: int, noise_type: Optional[str]) -> str:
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
    return np.random.choice(cand)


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

    X_list, Y_list = [], []
    total = 0
    T_ref = None

    for ber in train_bers:
        for nt in train_noise_types:
            if total >= max_train_windows:
                break
            try:
                p = _pick_noise_random(noise_dir, ber=ber, noise_type=nt)
                Xb, Yb = _load_pair(p, clean_dir, receptive_field)
                if T_ref is None:
                    T_ref = int(Xb.shape[1])
                elif int(Xb.shape[1]) != T_ref:
                    print(f"[EXP7/RF]  skip (T mismatch): {os.path.basename(p)}")
                    continue
                remaining = max_train_windows - total
                take = min(len(Xb), remaining)
                if take <= 0:
                    continue
                if take < len(Xb):
                    idx = np.random.default_rng().choice(len(Xb), size=take, replace=False)
                    Xb, Yb = Xb[idx], Yb[idx]
                X_list.append(Xb)
                Y_list.append(Yb)
                total += take
                print(f"[EXP7/RF]  train add: {os.path.basename(p)} BER{ber}/{nt} "
                      f"windows={take} total={total}")
            except Exception as e:
                print(f"[EXP7/RF]  train skip: {e}")

    if total == 0:
        raise RuntimeError("RF: assembled 0 training windows.")

    Xtr = np.concatenate(X_list, axis=0)
    Ytr = np.concatenate(Y_list, axis=0)
    T = int(Xtr.shape[1])
    center = T // 2

    Xf = bits_windows_to_float_series(Xtr)
    y = decode_centers_from_bits(Ytr, [center]).reshape(-1)

    model = RandomForestRegressor(
        n_estimators=rf_estimators,
        max_depth=rf_max_depth,
        min_samples_leaf=rf_min_samples_leaf,
        n_jobs=-1,
        random_state=random_state,
    )
    print(f"[EXP7/RF]  fitting RF: windows={len(Xf)} T={T} center={center}")
    model.fit(_rf_features(Xf), y)
    model._exp7_center = center
    model._exp7_T = T
    return model


def save_rf_model(model: Any, out_dir: Path) -> Path:
    """Serialize RF model to disk using joblib. Returns saved path."""
    if _joblib is None:
        raise ImportError("joblib is required for RF serialization (pip install joblib).")
    path = out_dir / "rf_model.joblib"
    _joblib.dump(model, path)
    print(f"[EXP7/RF]  Saved model: {path}")
    return path


def load_rf_model(path: Path) -> Any:
    if _joblib is None:
        raise ImportError("joblib is required for RF serialization.")
    return _joblib.load(path)


# ── RF evaluation on manifest ──────────────────────────────────────────────────

def eval_rf_on_manifest(
    model: Any,
    manifest: Dict[int, List[str]],
    clean_dir: str,
    receptive_field: int,
    trim_pct: float = 0.05,
    n_histogram_bins: int = 100,
) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[int, np.ndarray]]:
    """
    Evaluate an RF model on the shared manifest.

    Returns
    -------
    per_file_rows  : one row per (ber, file) with rmse
    per_ber_rows   : aggregated RMSE per BER
    residual_rows  : residual summary stats per (ber, file)
    ber_bit_errors : {ber: (32,) float64} per-bit-position error rate
    """
    center = int(model._exp7_center)
    per_file: List[Dict] = []
    residual_rows: List[Dict] = []

    # Accumulate per-BER residuals and bit errors for aggregation
    ber_residuals: Dict[int, List[float]] = {}
    ber_pred_bits: Dict[int, List[np.ndarray]] = {}
    ber_true_bits: Dict[int, List[np.ndarray]] = {}

    for ber, files in sorted(manifest.items()):
        for p in files:
            try:
                Xb, Yb = _load_pair(p, clean_dir, receptive_field)
                T = int(Xb.shape[1])
                Xf = bits_windows_to_float_series(Xb)

                y_pred = model.predict(_rf_features(Xf)).reshape(-1).astype(np.float32)
                y_true = decode_centers_from_bits(Yb, [center]).reshape(-1).astype(np.float32)

                val = rmse(y_pred, y_true)
                residuals = (y_pred - y_true).astype(np.float64)

                # Encode float predictions to IEEE 754 bits for bit-error analysis
                pred_bits = floats_to_bits32(y_pred)   # (N, 32)
                true_bits = floats_to_bits32(y_true)   # (N, 32)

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

                print(f"[EXP7/RF]  eval BER{ber} {os.path.basename(p)}: "
                      f"rmse={val:.6f}  n={len(y_pred)}")
            except Exception as e:
                print(f"[EXP7/RF]  eval error {os.path.basename(p)}: {e}")

    per_ber = _agg_per_ber(per_file, trim_pct)

    # Per-BER bit error rates
    ber_bit_errors: Dict[int, np.ndarray] = {}
    for ber in sorted(ber_pred_bits.keys()):
        pb = np.concatenate(ber_pred_bits[ber], axis=0)
        tb = np.concatenate(ber_true_bits[ber], axis=0)
        ber_bit_errors[ber] = bit_error_rate_per_position(pb, tb)

    return per_file, per_ber, residual_rows, ber_bit_errors


def write_residual_histogram_csv(
    ber_residuals: Dict[int, List[float]],
    path: Path,
    n_bins: int = 100,
) -> None:
    """Write a pooled residual histogram CSV with one row per bin."""
    all_residuals = []
    for vals in ber_residuals.values():
        all_residuals.extend(vals)

    centers, counts = residual_histogram(np.array(all_residuals), n_bins=n_bins)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["bin_center", "count"])
        w.writeheader()
        for c, n in zip(centers, counts):
            w.writerow({"bin_center": f"{c:.8g}", "count": int(n)})


def write_bit_error_rate_csv(
    ber_bit_errors: Dict[int, np.ndarray],
    path: Path,
    method: str,
) -> None:
    """
    Write per-BER, per-bit-position error rates.
    Columns: method, ber, bit_00..bit_31
    bit_00 = sign, bit_01-08 = exponent, bit_09-31 = mantissa (MSB first)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "ber"] + BIT_NAMES
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for ber in sorted(ber_bit_errors.keys()):
            row: Dict[str, Any] = {"method": method, "ber": ber}
            for i, name in enumerate(BIT_NAMES):
                row[name] = f"{ber_bit_errors[ber][i]:.8f}"
            w.writerow(row)


# ── custom_model inference helpers ────────────────────────────────────────────

def _build_mlp_model_from_config(config: Dict[str, Any]) -> Any:
    """
    Reconstruct the fixed CNN+MLP model for post-hoc weight loading.

    Strategy (in order):
      1. Try ModelBuilder with init_data={'input_shape': FIXED_INPUT_SHAPE}.
      2. If ModelBuilder import fails OR .build() raises, fall back to a
         direct Keras functional build that mirrors the fixed backbone exactly:
           CNN encoder: depth=5, filters=[32,64,128,256,256], strides=[2,2,2,2,1]
           Latent:      Dense(256) x2  (mu + log_var; we use mu path only for eval)
           Decoder MLP: Dense(256, relu) -> Dense(prod(input_shape), sigmoid)
                        -> Reshape(input_shape)
         This is eval-only inference — the architecture must match the trained
         weights exactly.  If it still fails, the error message tells you which
         layer shape mismatched so you can adjust.

    Input shape is hardcoded to FIXED_INPUT_SHAPE = (33, 32) because:
      - We know the fixed backbone exactly (mirrors exp6 best config).
      - Avoids needing FileDiscovery / init_data in exp7 post-hoc eval.
    """
    lbl = CUSTOM_MODEL_LABEL.upper()

    # ── Attempt 1: ModelBuilder ────────────────────────────────────────────────
    try:
        from experiments.builders.model_builder import ModelBuilder
        init_data = {"input_shape": FIXED_INPUT_SHAPE}
        builder = ModelBuilder(config, init_data)
        model = builder.build()
        print(f"[EXP7/{lbl}] Built model via ModelBuilder  input_shape={FIXED_INPUT_SHAPE}")
        return model
    except ImportError as e:
        print(f"[EXP7/{lbl}] ModelBuilder not importable ({e}); using direct Keras build.")
    except Exception as e:
        print(f"[EXP7/{lbl}] ModelBuilder.build() failed ({e}); using direct Keras build.")

    # ── Attempt 2: call build_vae from the repo directly ─────────────────────
    # Now that we have the source (vae_builder.py, encoder_factory.py, vae_model.py,
    # vae_decoder.py), the correct approach is to let the repo build the model
    # with the same config that was used during training.  This guarantees exact
    # layer names, sub-model structure, and weight count.
    #
    # The trained model used:
    #   encoder:  CNN (cnn2d backbone), depth=5, filters=[32,64,128,256,256],
    #             strides=[2,2,2,2,1], d_model=128, hidden=128
    #   latent:   z_dim=256  (z_mean + z_log_var Dense layers inside encoder)
    #   decoder:  MLP  (3-layer: Dense(256→128)→Dense(128→256)→Dense(256→32))
    #   target:   center (predict_center=True → output shape (32,))
    #
    # build_vae returns a VAE(encoder, decoder) model whose .encoder and .decoder
    # sub-models have exactly the names and layer structure saved in the h5 file.

    if tf is None:
        raise ImportError("TensorFlow required to build the custom model fallback.")

    try:
        from models.vae_builder import build_vae

        # Build a config that matches the training run exactly.
        # These values come from FIXED_* constants set at the top of exp7
        # and verified against the h5 weight shapes.
        build_config = {
            "model_type": "cnn",               # confirmed: runner log shows model_type=cnn
            "input_shape": [257, 32],           # confirmed: T=257 F=32 from runner log
            "receptive_field": 257,
            "latent_dim": 256,                  # confirmed: override latent_dim=256
            "beta": 0.0,                        # confirmed: yaml beta=0.0
            "encoder": {
                "type": "cnn",
                "name": "cnn",
                "hidden": 128,                  # yaml hidden=128
                "d_model": 128,
                "dropout": 0.10,               # yaml dropout=0.10
                "l2": 1e-4,                    # yaml l2=1e-4
                "cnn_depth": FIXED_CNN_DEPTH,
                "cnn_strides_time": FIXED_CNN_STRIDES,
                "cnn_filters": FIXED_CNN_FILTERS,
                "filters": FIXED_CNN_FILTERS,
                "depth": FIXED_CNN_DEPTH,
                "n_layers": FIXED_CNN_DEPTH,
                "cnn_kernel_time": 9,
                "cnn_kernel_bits": 3,
                "cnn_residual": True,
                "cnn_use_1x1_mix": True,
                "cnn_mix_filters": 128,
                "pooling": "center_flatten",
                "center_pool_width": 1,
            },
            "decoder": {
                "type": FIXED_DECODER,         # "mlp"
            },
            "decoder_type": FIXED_DECODER,
            "data": {
                "receptive_field": 257,
                "predict_center": True,
                "target_mode": "center",
            },
            "debug": {"print_vae_builder": False, "print_encoder_factory": False},
        }

        vae = build_vae(build_config)
        print(f"[EXP7/{lbl}] Built model via build_vae()  "
              f"encoder={vae.encoder.name}  decoder={vae.decoder.name}")
        return vae

    except ImportError as e:
        print(f"[EXP7/{lbl}] build_vae not importable ({e}); using hardcoded Keras fallback.")
    except Exception as e:
        print(f"[EXP7/{lbl}] build_vae failed ({e}); using hardcoded Keras fallback.")

    # ── Attempt 3: last-resort hardcoded Keras build ─────────────────────────
    # Only reached if the repo's own builder is unavailable.
    # Mirrors the VAE structure as closely as possible for weight loading.
    import tensorflow as _tf
    keras = _tf.keras
    L = keras.layers

    print(f"[EXP7/{lbl}] Building hardcoded VAE fallback "
          f"input_shape={FIXED_INPUT_SHAPE} z_dim={FIXED_Z_DIM}")

    T, B = FIXED_INPUT_SHAPE

    # CNN trunk — named to match encoder_factory's cnn2d prefix
    bb_in = keras.Input(shape=(T, B, 1), name="x_in")
    x = bb_in
    for i, (f, s) in enumerate(zip(FIXED_CNN_FILTERS, FIXED_CNN_STRIDES)):
        x = L.Conv2D(f, (9, 3), strides=(s, 1), padding="same",
                     name=f"cnn2d_conv{i+1}")(x)
        x = L.BatchNormalization(name=f"cnn2d_bn{i+1}")(x)
        x = L.LeakyReLU(name=f"cnn2d_act{i+1}")(x)
    x = L.GlobalAveragePooling2D(name="cnn2d_gap2d")(x)
    x = L.Dense(128, activation="relu", name="cnn2d_proj")(x)
    trunk = keras.Model(inputs=bb_in, outputs=x, name=f"encoder_trunk_cnn")

    enc_in = keras.Input(shape=(T, B), name="x_in")
    h = L.Reshape((T, B, 1))(enc_in)
    h = trunk(h)
    z_mean   = L.Dense(FIXED_Z_DIM, name="z_mean")(h)
    z_log_var = L.Dense(FIXED_Z_DIM, name="z_log_var")(h)
    encoder = keras.Model(inputs=enc_in, outputs=[z_mean, z_log_var, z_mean],
                          name="encoder_vae")

    dec_in = keras.Input(shape=(FIXED_Z_DIM,), name="dec_in")
    d = L.Dense(128, name="dense")(dec_in)
    d = L.Dense(256, name="dense_1")(d)
    d = L.Dense(32, activation="sigmoid", name="dense_2")(d)
    decoder = keras.Model(inputs=dec_in, outputs=d, name="decoder")

    x_in = keras.Input(shape=(T, B), name="x_in")
    zm, _, _ = encoder(x_in)
    out = decoder(zm)
    model = keras.Model(inputs=x_in, outputs=out, name="cnn_vae_eval_fallback")
    model.summary(print_fn=lambda s: print(f"[EXP7/{lbl}]   {s}"))
    return model


def _find_best_weights(out_dir: Path) -> Optional[Path]:
    """
    Locate the best checkpoint written by exp_runner's trainer.

    exp_runner writes into a timestamped subdir, e.g.:
      rep0/cnn_20260427_201055/ckpt/best.weights.h5

    So we search recursively under out_dir rather than assuming
    weights sit directly inside it.

    Priority:
      1. Any file named exactly 'best.weights.h5' (recursive)
      2. Any file named exactly 'best.h5' (recursive)
      3. Most-recently-modified *.weights.h5 anywhere under out_dir
      4. Most-recently-modified *.h5 anywhere under out_dir
    """
    # Priority 1 & 2: prefer 'best' named checkpoints at any depth
    for name in ("best.weights.h5", "best.h5"):
        hits = sorted(out_dir.rglob(name), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            print(f"[EXP7/{CUSTOM_MODEL_LABEL.upper()}] Found weights: {hits[0]}")
            return hits[0]

    # Priority 3 & 4: fall back to most-recently-modified h5 anywhere
    for pattern in ("*.weights.h5", "*.h5"):
        hits = sorted(out_dir.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            print(f"[EXP7/{CUSTOM_MODEL_LABEL.upper()}] Found weights (fallback): {hits[0]}")
            return hits[0]

    return None


def _copy_or_symlink_weights(src: Path, dst: Path) -> None:
    """Copy best weights into exp7's rep output dir for archival."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(src, dst)
        print(f"[EXP7/{CUSTOM_MODEL_LABEL.upper()}] Archived weights -> {dst}")
    except Exception as e:
        print(f"[EXP7/{CUSTOM_MODEL_LABEL.upper()}] Could not archive weights ({e}); continuing.")


def _sliding_window_predict_mlp(
    vae: Any,
    noisy_bits: np.ndarray,
    receptive_field: int = FIXED_RECEPTIVE_FIELD,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Run per-window inference using encoder -> decoder directly.

    This bypasses vae.call(), which may depend on training-time objects/loss
    hooks that are None during post-hoc reconstruction.
    """
    if tf is None:
        raise ImportError("TensorFlow required for custom model inference.")

    noisy_bits = np.asarray(noisy_bits, dtype=np.float32)
    N, T, B = noisy_bits.shape
    assert B == 32, f"Expected 32 bits per step, got {B}"

    preds = np.empty(N, dtype=np.float32)

    encoder = getattr(vae, "encoder", None)
    decoder = getattr(vae, "decoder", None)
    if encoder is None or decoder is None:
        raise RuntimeError("VAE object does not expose .encoder and .decoder.")

    for i0 in range(0, N, batch_size):
        batch = noisy_bits[i0: i0 + batch_size]
        x_in = tf.convert_to_tensor(batch, dtype=tf.float32)

        # Some Keras models accept tensor input; some single-input models
        # reconstructed from a list of inputs expect [tensor].
        try:
            enc_out = encoder(x_in, training=False)
        except Exception:
            enc_out = encoder([x_in], training=False)

        # Expected VAE encoder output is usually:
        #   [z_mean, z_log_var, z]
        # For deterministic eval, use z_mean.
        if isinstance(enc_out, dict):
            if "z_mean" in enc_out:
                z = enc_out["z_mean"]
            elif "mu" in enc_out:
                z = enc_out["mu"]
            elif "z" in enc_out:
                z = enc_out["z"]
            else:
                # fallback: first tensor value
                z = next(v for v in enc_out.values() if tf.is_tensor(v))
        elif isinstance(enc_out, (tuple, list)):
            z = enc_out[0]
        else:
            z = enc_out

        dec_out = decoder(z, training=False)

        if isinstance(dec_out, dict):
            for k in ("recon_x", "reconstruction", "recon", "x_recon", "x_hat", "output", "probs"):
                if k in dec_out:
                    recon = dec_out[k]
                    break
            else:
                recon = next(v for v in dec_out.values() if tf.is_tensor(v))
        else:
            recon = dec_out

        rb = recon.numpy() if tf.is_tensor(recon) else np.asarray(recon)

        # Expected center decoder output: (batch, 32)
        # Legacy fallback: (batch, T, 32)
        if rb.ndim == 3:
            center_probs = rb[:, rb.shape[1] // 2, :]
        elif rb.ndim == 2:
            center_probs = rb
        else:
            raise RuntimeError(f"Unexpected decoder output shape: {rb.shape}")

        pred_bits = (center_probs > 0.5).astype(np.uint8)
        preds[i0: i0 + len(batch)] = bits32_to_floats(pred_bits)

    return preds


def _extract_recon_tensor(out: Any, expect_last_dim: int = 32) -> Any:
    """Simplified version of exp_runner._extract_reconstruction_from_model_output."""
    if tf is not None and tf.is_tensor(out):
        return out
    if isinstance(out, dict):
        for k in ("reconstruction", "recon", "x_recon", "x_hat", "y_pred", "decoded", "output", "probs"):
            if k in out:
                return out[k]
        # Fallback: first tensor
        for v in out.values():
            if tf is not None and tf.is_tensor(v):
                return v
    if isinstance(out, (tuple, list)):
        for v in out:
            if tf is not None and tf.is_tensor(v):
                return v
    raise RuntimeError(f"Cannot extract reconstruction from model output: {type(out)}")


def _build_fixed_arch_config() -> Dict[str, Any]:
    """Return a minimal config dict describing the fixed backbone."""
    return {
        "model_type": "vae",
        "seed": 0,
        "encoder": {
            "type": "cnn",
            "cnn_depth": FIXED_CNN_DEPTH,
            "cnn_strides_time": FIXED_CNN_STRIDES,
            "cnn_filters": FIXED_CNN_FILTERS,
            "depth": FIXED_CNN_DEPTH,
            "n_layers": FIXED_CNN_DEPTH,
        },
        "latent_dim": FIXED_Z_DIM,
        "z_dim": FIXED_Z_DIM,
        "latent": {"dim": FIXED_Z_DIM, "z_dim": FIXED_Z_DIM},
        "decoder": {"type": FIXED_DECODER},
        "decoder_type": FIXED_DECODER,
        "data": {
            "receptive_field": FIXED_RECEPTIVE_FIELD,
            "predict_center": True,
            "predict_window": False,
        },
        "receptive_field": FIXED_RECEPTIVE_FIELD,
    }


def _load_weights_from_h5_by_numpy(model: Any, weights_path: str) -> None:
    """
    Load weights from a Keras 3 object-graph h5 file into a VAE model.

    The h5 structure (Keras 3 object-graph format):
      encoder/layers/<layer_name>/vars/0,1,...
      decoder/layers/<layer_name>/vars/0,1,...

    model is expected to be either:
      - A VAE instance with .encoder and .decoder sub-models (from build_vae)
      - A functional model with sub-models named 'encoder' and 'decoder'

    We walk each sub-model's layers in graph-execution order and pull
    vars from the matching h5 group by name, bypassing alphabetical ordering.
    """
    import h5py

    def read_vars(group) -> list:
        """Read vars/0, vars/1, ... from a layer group in index order."""
        if 'vars' not in group:
            return []
        vars_grp = group['vars']
        indices = sorted(int(k) for k in vars_grp.keys())
        return [vars_grp[str(i)][()] for i in indices]

    def get_layer_type(layer_name: str) -> str:
        """
        Map any encoder_factory layer name to its Keras generic type string.

        Keras saves layers under auto-assigned names:
          1st Conv2D → 'conv2d', 2nd → 'conv2d_1', ...
          1st BatchNorm → 'batch_normalization', 2nd → 'batch_normalization_1', ...

        encoder_factory names layers with a 'cnn2d_' prefix + semantic suffix:
          cnn2d_conv{i}     → Conv2D      → 'conv2d'
          cnn2d_bn{i}       → BN          → 'batch_normalization'
          cnn2d_skipproj_{i} → Conv2D     → 'conv2d'
          cnn2d_resbn{i}    → BN          → 'batch_normalization'
          cnn2d_mix_1x1     → Conv2D      → 'conv2d'
          cnn2d_center_readout → Dense    → 'dense'
          cnn2d_center_readout_drop → Dropout → 'dropout'  (center_flatten path)
          cnn2d_proj        → Dense       → 'dense'        (gap2d/center path)
          cnn2d_proj_drop   → Dropout     → 'dropout'
          cnn2d_drop        → Dropout     → 'dropout'      (pre-pool dropout)
          cnn2d_act{i}      → LeakyReLU   → 'leaky_re_lu'
          cnn2d_resact{i}   → LeakyReLU   → 'leaky_re_lu'
          cnn2d_mix_act     → LeakyReLU   → 'leaky_re_lu'
          cnn2d_resadd{i}   → Add         (no weights, skipped)
          cnn2d_to_hw1      → Reshape     (no weights, skipped)
          cnn2d_gap2d       → GlobalAvgPool2D (no weights, skipped)
          z_mean / z_log_var → Dense

        For layers without the cnn2d_ prefix (z_mean, z_log_var):
          z_mean / z_log_var → 'dense'
        """
        n = layer_name.lower()

        # Strip known prefixes
        for prefix in ('cnn2d_', 'enc_', 'dec_', 'encoder_trunk_'):
            if n.startswith(prefix):
                n = n[len(prefix):]
                break

        # Explicit suffix patterns (most specific first)
        if n.startswith('skipproj') or n.startswith('mix_1x1') or n.startswith('conv'):
            return 'conv2d'
        if n.startswith('resbn') or n.startswith('bn') or 'batch_norm' in n:
            return 'batch_normalization'
        if n.startswith('resact') or n.startswith('act') or n.startswith('leaky') or n.startswith('lrelu') or n == 'mix_act':
            return 'leaky_re_lu'
        if 'readout_drop' in n or 'proj_drop' in n or n == 'drop' or n.startswith('center_readout_drop'):
            return 'dropout'
        if 'readout' in n or 'center_readout' in n or 'proj' in n or n == 'dense' or n.startswith('fc') or n == 'out':
            return 'dense'
        if n.startswith('drop'):
            return 'dropout'
        if n.startswith('flat'):
            return 'flatten'
        if n.startswith('reshape') or n.startswith('to_hw'):
            return 'reshape'
        if 'pool' in n or n.startswith('lambda') or 'center_pool' in n or 'center_time' in n or 'center_slice' in n:
            return 'lambda'
        if n.startswith('resadd') or n == 'add':
            return 'add'
        # Latent heads (no cnn2d_ prefix)
        if 'z_mean' in layer_name or 'z_log_var' in layer_name or 'z_mu' in layer_name:
            return 'dense'
        return n  # fallback

    def load_submodel_in_graph_order(h5_submodel_grp, keras_submodel) -> list:
        """
        Walk keras_submodel.layers in graph order, load vars from h5 by
        positional type matching.

        The h5 uses Keras auto-names: 'conv2d', 'conv2d_1', 'conv2d_2', ...
        Our model uses prefixed names: 'cnn2d_conv1', 'cnn2d_conv2', ...

        We match by type position: the Nth layer of type X in model order
        maps to h5 key '<type>' (if N=0) or '<type>_N' (if N>0).
        This is exactly how Keras assigns names during model construction.
        """
        result = []
        if 'layers' not in h5_submodel_grp:
            return result
        layers_grp = h5_submodel_grp['layers']
        available = set(layers_grp.keys())

        # Count occurrences of each type as we traverse in model order
        type_counters: dict = {}

        for layer in keras_submodel.layers:
            # Skip weightless layers (InputLayer, Add with no params, etc.)
            if not layer.weights:
                continue

            # Check if this is a nested sub-model (has its own layers)
            h5_key_direct = None
            if hasattr(layer, 'layers') and len(getattr(layer, 'layers', [])) > 1:
                # It's a nested sub-model — find it in h5 by name or 'functional'
                candidate = layer.name
                if candidate not in available:
                    if layer.name.startswith('encoder_trunk_') and 'functional' in available:
                        candidate = 'functional'
                    else:
                        candidate = 'functional' if 'functional' in available else None
                if candidate and candidate in available and 'layers' in layers_grp[candidate]:
                    nested = load_submodel_in_graph_order(layers_grp[candidate], layer)
                    result.extend(nested)
                    continue
                # If no sub-model group found, fall through to type matching

            # Type-based positional matching
            ltype = get_layer_type(layer.name)
            count = type_counters.get(ltype, 0)
            h5_key_direct = ltype if count == 0 else f"{ltype}_{count}"
            type_counters[ltype] = count + 1

            if h5_key_direct not in available:
                raise RuntimeError(
                    f"Layer '{layer.name}' → type '{ltype}' index {count} "
                    f"→ h5 key '{h5_key_direct}' not found. "
                    f"Available: {sorted(available)}"
                )

            arrays = read_vars(layers_grp[h5_key_direct])
            if len(arrays) != len(layer.weights):
                raise RuntimeError(
                    f"Layer '{layer.name}' (h5 '{h5_key_direct}'): "
                    f"h5 has {len(arrays)} vars, model has {len(layer.weights)}"
                )
            result.extend(arrays)
        return result

    # Get encoder and decoder — handle both VAE object and wrapped functional
    encoder_model = getattr(model, 'encoder', None)
    decoder_model = getattr(model, 'decoder', None)
    if encoder_model is None:
        encoder_model = next((l for l in model.layers if l.name.startswith('encoder')), None)
    if decoder_model is None:
        decoder_model = next((l for l in model.layers if l.name.startswith('decoder')), None)
    if encoder_model is None or decoder_model is None:
        raise RuntimeError(
            f"Cannot find encoder/decoder in model. "
            f"Layer names: {[l.name for l in model.layers]}"
        )

    with h5py.File(weights_path, 'r') as f:
        if 'encoder' not in f or 'decoder' not in f:
            raise RuntimeError(f"h5 file missing 'encoder' or 'decoder' top-level group.")

        enc_arrays = load_submodel_in_graph_order(f['encoder'], encoder_model)
        dec_arrays = load_submodel_in_graph_order(f['decoder'], decoder_model)

    encoder_model.set_weights(enc_arrays)
    decoder_model.set_weights(dec_arrays)

    print(f"[EXP7/CUSTOM_MODEL] Loaded weights via graph-order extraction: "
          f"encoder({len(enc_arrays)}) decoder({len(dec_arrays)}) arrays.")


def eval_mlp_on_manifest(
    weights_path: Path,
    manifest: Dict[int, List[str]],
    clean_dir: str,
    receptive_field: int = FIXED_RECEPTIVE_FIELD,
    trim_pct: float = 0.05,
    n_histogram_bins: int = 100,
    model_config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[int, np.ndarray]]:
    """
    Post-hoc custom model evaluation on the shared manifest (Option B).

    Reconstructs the fixed CNN+MLP model, loads best weights, and runs
    inference over all manifest files — giving exp7 direct access to
    per-window float predictions for residual and bit-error analysis.

    Returns same tuple shape as eval_rf_on_manifest:
      (per_file_rows, per_ber_rows, residual_rows, ber_bit_errors)
    """
    if tf is None:
        raise ImportError("TensorFlow required for custom model post-hoc evaluation.")

    config = model_config or _build_fixed_arch_config()
    vae = _build_mlp_model_from_config(config)

    lbl = CUSTOM_MODEL_LABEL.upper()
    print(f"[EXP7/{lbl}] Loading weights from: {weights_path}")
    try:
        # Use the numpy graph-order loader — it handles both VAE objects
        # (with .encoder/.decoder attributes) and wrapped functional models.
        _load_weights_from_h5_by_numpy(vae, str(weights_path))
        print(f"[EXP7/{lbl}] Weights loaded successfully.")
    except Exception as e:
        print(f"[EXP7/{lbl}] ERROR loading weights: {e}")
        raise RuntimeError(f"Could not load weights from {weights_path}: {e}") from e

    center = receptive_field // 2
    per_file: List[Dict] = []
    residual_rows: List[Dict] = []
    ber_pred_bits: Dict[int, List[np.ndarray]] = {}
    ber_true_bits: Dict[int, List[np.ndarray]] = {}

    for ber, files in sorted(manifest.items()):
        for p in files:
            try:
                Xb, Yb = _load_pair(p, clean_dir, receptive_field)

                # Custom model predicts float at center timestep for each window
                y_pred = _sliding_window_predict_mlp(
                    vae, Xb, receptive_field=receptive_field
                )   # (N,) float32

                y_true = decode_centers_from_bits(Yb, [center]).reshape(-1).astype(np.float32)

                val = rmse(y_pred, y_true)
                residuals = (y_pred.astype(np.float64) - y_true.astype(np.float64))

                pred_bits = floats_to_bits32(y_pred)   # (N, 32)
                true_bits = floats_to_bits32(y_true)   # (N, 32)

                per_file.append({
                    "method": CUSTOM_MODEL_LABEL,
                    "ber": int(ber),
                    "file": os.path.basename(p),
                    "rmse": float(val),
                    "n_windows": int(Xb.shape[0]),
                    "T": int(Xb.shape[1]),
                })

                rs = residual_summary(residuals)
                residual_rows.append({
                    "method": CUSTOM_MODEL_LABEL,
                    "ber": int(ber),
                    "file": os.path.basename(p),
                    **{k: f"{v:.8g}" for k, v in rs.items()},
                })

                ber_pred_bits.setdefault(int(ber), []).append(pred_bits)
                ber_true_bits.setdefault(int(ber), []).append(true_bits)

                print(f"[EXP7/{lbl}] eval BER{ber} {os.path.basename(p)}: "
                      f"rmse={val:.6f}  n={len(y_pred)}")
            except Exception as e:
                    import traceback
                    print(f"[EXP7/CUSTOM_MODEL] eval error {os.path.basename(p)}: {e}")
                    traceback.print_exc()

    per_ber = _agg_per_ber(per_file, trim_pct, method=CUSTOM_MODEL_LABEL)

    ber_bit_errors: Dict[int, np.ndarray] = {}
    for ber in sorted(ber_pred_bits.keys()):
        pb = np.concatenate(ber_pred_bits[ber], axis=0)
        tb = np.concatenate(ber_true_bits[ber], axis=0)
        ber_bit_errors[ber] = bit_error_rate_per_position(pb, tb)

    return per_file, per_ber, residual_rows, ber_bit_errors


# ── custom_model training via exp_runner ──────────────────────────────────────

def run_mlp_rep(
    base_yaml: Path,
    out_dir: Path,
    seed: int,
    gpus: Optional[str],
    manifest: Dict[int, List[str]],
    runner_args: List[str],
) -> Optional[Path]:
    """
    Launch exp_runner.py for one custom model repeat.
    Returns the rep output directory (which contains ckpt/ and eval CSVs),
    or None on failure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_str_keys = {str(k): v for k, v in manifest.items()}

    override: Dict[str, Any] = {
        "seed": int(seed),
        "noise_dir": "data/datasets/lla_u32_v1/noisy_u32",
        "clean_dir": "data/Clean",
        "paths": {
            "out_root": str(out_dir),
            "out_root_rel": str(out_dir),
            "output_dir": str(out_dir),
            "noise_dir": "data/datasets/lla_u32_v1/noisy_u32",
            "clean_dir": "data/Clean",
        },
        "out_root": str(out_dir),
        "out_dir": str(out_dir),

        "encoder": {
            "type": "cnn",
            "cnn_depth": FIXED_CNN_DEPTH,
            "cnn_strides_time": FIXED_CNN_STRIDES,
            "cnn_filters": FIXED_CNN_FILTERS,
            "depth": FIXED_CNN_DEPTH,
            "n_layers": FIXED_CNN_DEPTH,
        },
        "latent_dim": FIXED_Z_DIM,
        "z_dim": FIXED_Z_DIM,
        "zdim": FIXED_Z_DIM,
        "latent": {"dim": FIXED_Z_DIM, "z_dim": FIXED_Z_DIM, "latent_dim": FIXED_Z_DIM},
        "decoder": {"type": FIXED_DECODER},
        "decoder_type": FIXED_DECODER,
        "decoder_variant": FIXED_DECODER,
        "model": {
            "encoder": "cnn",
            "encoder_type": "cnn",
            "decoder": FIXED_DECODER,
            "decoder_type": FIXED_DECODER,
            "latent_dim": FIXED_Z_DIM,
            "z_dim": FIXED_Z_DIM,
        },
        "eval_manifest": manifest_str_keys,
        "eval_file_manifest": manifest_str_keys,
    }

    override_path = out_dir / "config_override.json"
    override_path.write_text(json.dumps(override, indent=2), encoding="utf-8")

    env = os.environ.copy()
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpus)

    cmd = [
        sys.executable,
        str(RUNNER_PATH),
        RUNNER_CONFIG_FLAG, str(base_yaml),
        RUNNER_OVERRIDE_FLAG, str(override_path),
    ] + list(runner_args)

    log_path = out_dir / "runner_exp7.log"
    lbl = CUSTOM_MODEL_LABEL.upper()
    print(f"[EXP7/{lbl}] Launching exp_runner seed={seed} out={out_dir}")
    print(f"[EXP7/{lbl}] cmd: {' '.join(cmd)}")

    t0 = time.time()
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"[EXP7] cmd: {' '.join(cmd)}\n")
            logf.write(f"[EXP7] seed={seed}  decoder={FIXED_DECODER}  "
                       f"z_dim={FIXED_Z_DIM}  cnn_filters={FIXED_CNN_FILTERS}\n\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except Exception as e:
        rc = 999
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n[EXP7] EXCEPTION: {e}\n")

    elapsed = time.time() - t0
    status = "OK" if rc == 0 else f"FAIL(rc={rc})"
    print(f"[EXP7/{lbl}] rep done: status={status}  elapsed={elapsed/60:.1f}m")

    return out_dir if rc == 0 else None


def _find_file(root: Path, filename: str) -> Optional[Path]:
    for p in root.rglob(filename):
        if p.is_file():
            return p
    return None


# ── aggregation helpers ────────────────────────────────────────────────────────

def _safe_float(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _safe_int(v: Any) -> Optional[int]:
    try:
        return int(v)
    except Exception:
        return None


def _agg_per_ber(
    per_file: List[Dict],
    trim_pct: float = 0.05,
    method: str = "rf",
) -> List[Dict]:
    by_ber: Dict[int, List[float]] = {}
    for r in per_file:
        by_ber.setdefault(int(r["ber"]), []).append(float(r["rmse"]))

    out = []
    for ber, vals in sorted(by_ber.items()):
        n = len(vals)
        mean_plain = float(np.mean(vals))
        k = max(0, int(math.floor(n * trim_pct)))
        trimmed = sorted(vals)[k: n - k] if (n - 2 * k) > 0 else vals
        mean_trim = float(np.mean(trimmed))
        out.append({
            "method": method,
            "ber": ber,
            METRIC_PLAIN: mean_plain,
            METRIC_TRIM: mean_trim,
            "n_files": n,
        })
    return out


def _mean_std(vals: List[float]) -> Tuple[Optional[float], Optional[float]]:
    xs = [v for v in vals if v is not None and math.isfinite(v)]
    if not xs:
        return None, None
    m = float(np.mean(xs))
    s = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
    return m, s


# ── CSV writers ────────────────────────────────────────────────────────────────

def write_all_runs_csv(out_root: Path, all_rows: List[Dict]) -> Path:
    path = out_root / "exp7_all_runs.csv"
    fieldnames = ["method", "rep", "seed", "ber", METRIC_PLAIN, METRIC_TRIM]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    return path


def write_summary_by_method_ber(out_root: Path, all_rows: List[Dict]) -> Path:
    path = out_root / "exp7_summary_by_method_ber.csv"
    groups: Dict[Tuple[str, int], Dict[str, List]] = {}
    for r in all_rows:
        key = (str(r["method"]), int(r["ber"]))
        g = groups.setdefault(key, {METRIC_PLAIN: [], METRIC_TRIM: [], "reps": []})
        g[METRIC_PLAIN].append(_safe_float(r.get(METRIC_PLAIN)))
        g[METRIC_TRIM].append(_safe_float(r.get(METRIC_TRIM)))
        g["reps"].append(r.get("rep"))

    fieldnames = [
        "method", "ber", "n_reps",
        f"mean_{METRIC_PLAIN}", f"std_{METRIC_PLAIN}",
        f"mean_{METRIC_TRIM}", f"std_{METRIC_TRIM}",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for (method, ber), g in sorted(groups.items()):
            mp, sp = _mean_std(g[METRIC_PLAIN])
            mt, st = _mean_std(g[METRIC_TRIM])
            w.writerow({
                "method": method,
                "ber": ber,
                "n_reps": len(g["reps"]),
                f"mean_{METRIC_PLAIN}": "" if mp is None else f"{mp:.6f}",
                f"std_{METRIC_PLAIN}": "" if sp is None else f"{sp:.6f}",
                f"mean_{METRIC_TRIM}": "" if mt is None else f"{mt:.6f}",
                f"std_{METRIC_TRIM}": "" if st is None else f"{st:.6f}",
            })
    return path


def write_summary_by_method(out_root: Path, all_rows: List[Dict]) -> Path:
    path = out_root / "exp7_summary_by_method.csv"
    groups: Dict[str, Dict[str, List]] = {}
    for r in all_rows:
        key = str(r["method"])
        g = groups.setdefault(key, {METRIC_PLAIN: [], METRIC_TRIM: []})
        g[METRIC_PLAIN].append(_safe_float(r.get(METRIC_PLAIN)))
        g[METRIC_TRIM].append(_safe_float(r.get(METRIC_TRIM)))

    fieldnames = [
        "method", "n_observations",
        f"mean_{METRIC_PLAIN}", f"std_{METRIC_PLAIN}",
        f"mean_{METRIC_TRIM}", f"std_{METRIC_TRIM}",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for method, g in sorted(groups.items()):
            mp, sp = _mean_std(g[METRIC_PLAIN])
            mt, st = _mean_std(g[METRIC_TRIM])
            w.writerow({
                "method": method,
                "n_observations": len(g[METRIC_PLAIN]),
                f"mean_{METRIC_PLAIN}": "" if mp is None else f"{mp:.6f}",
                f"std_{METRIC_PLAIN}": "" if sp is None else f"{sp:.6f}",
                f"mean_{METRIC_TRIM}": "" if mt is None else f"{mt:.6f}",
                f"std_{METRIC_TRIM}": "" if st is None else f"{st:.6f}",
            })
    return path


def write_global_bit_error_rates(
    out_root: Path,
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]],
) -> Path:
    """
    Aggregate per-rep bit error rates into a global summary CSV.

    all_ber_bit_errors: { method -> { ber -> [rep0_errors(32,), rep1_errors(32,), ...] } }

    Output columns: method, ber, bit_00..bit_31
    Each cell is the mean error rate across all reps.
    bit_00=sign, bit_01-08=exponent, bit_09-31=mantissa.
    """
    path = out_root / "exp7_bit_error_rates.csv"
    fieldnames = ["method", "ber"] + BIT_NAMES
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for method in sorted(all_ber_bit_errors.keys()):
            for ber in sorted(all_ber_bit_errors[method].keys()):
                rep_arrays = all_ber_bit_errors[method][ber]
                if not rep_arrays:
                    continue
                stacked = np.stack(rep_arrays, axis=0)   # (n_reps, 32)
                mean_ber_per_bit = stacked.mean(axis=0)  # (32,)
                row: Dict[str, Any] = {"method": method, "ber": ber}
                for i, name in enumerate(BIT_NAMES):
                    row[name] = f"{mean_ber_per_bit[i]:.8f}"
                w.writerow(row)
    return path


def write_global_residual_summary(
    out_root: Path,
    all_residual_rows: Dict[str, List[Dict]],
) -> Path:
    """
    Aggregate per-file residual rows into a per-(method, ber) summary CSV.
    Stat columns: mean, std, median, p05, p25, p75, p95, rmse.
    """
    path = out_root / "exp7_residual_summary.csv"
    stat_keys = ["mean", "std", "median", "p05", "p25", "p75", "p95", "rmse"]
    fieldnames = ["method", "ber", "n_files"] + stat_keys

    # Collect per-(method, ber) lists of per-file stats
    groups: Dict[Tuple[str, int], Dict[str, List[float]]] = {}
    for method, rows in all_residual_rows.items():
        for r in rows:
            key = (method, int(r["ber"]))
            g = groups.setdefault(key, {k: [] for k in stat_keys})
            for k in stat_keys:
                v = _safe_float(r.get(k))
                if v is not None:
                    g[k].append(v)

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for (method, ber), g in sorted(groups.items()):
            row: Dict[str, Any] = {
                "method": method,
                "ber": ber,
                "n_files": len(g["rmse"]),
            }
            for k in stat_keys:
                vals = g[k]
                row[k] = f"{np.mean(vals):.8g}" if vals else ""
            w.writerow(row)
    return path


# ── human-readable summary ─────────────────────────────────────────────────────

def _fmt(v: Optional[float], digits: int = 6) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "   N/A  "
    return f"{v:.{digits}f}"


def _group_avg_bit_error(
    bit_errors: np.ndarray,
) -> Tuple[float, float, float]:
    """Return (sign_error, exponent_error, mantissa_error) averages."""
    sign_err = float(bit_errors[0])
    exp_err  = float(bit_errors[1:9].mean())
    man_err  = float(bit_errors[9:].mean())
    return sign_err, exp_err, man_err


def build_summary_text(
    all_rows: List[Dict],
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]],
    all_residual_rows: Dict[str, List[Dict]],
    repeats: int,
    seed: int,
    eval_bers: List[int],
) -> str:
    lines = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines += [
        "=" * 76,
        "EXP7 FINAL RESULTS SUMMARY",
        f"Generated: {ts}",
        f"Repeats: {repeats}  |  Seed: {seed}  |  BERs evaluated: {eval_bers}",
        "=" * 76,
        "",
    ]

    # ── Section 1: RMSE ────────────────────────────────────────────────────────
    lines += ["SECTION 1: RMSE (mean ± std over repeats)", "-" * 76]
    hdr = f"{'Method':<14} {'BER':>5}  {'mean_rmse':>12}  {'±':>9}  {'mean_rmse_trim5':>15}  {'±':>9}"
    lines.append(hdr)
    lines.append("-" * 76)

    groups_rmse: Dict[Tuple[str, int], Dict[str, List]] = {}
    for r in all_rows:
        key = (str(r["method"]), int(r["ber"]))
        g = groups_rmse.setdefault(key, {METRIC_PLAIN: [], METRIC_TRIM: []})
        g[METRIC_PLAIN].append(_safe_float(r.get(METRIC_PLAIN)))
        g[METRIC_TRIM].append(_safe_float(r.get(METRIC_TRIM)))

    for (method, ber), g in sorted(groups_rmse.items()):
        mp, sp = _mean_std(g[METRIC_PLAIN])
        mt, st = _mean_std(g[METRIC_TRIM])
        lines.append(
            f"{method:<14} {ber:>5}  {_fmt(mp):>12}  {_fmt(sp):>9}  "
            f"{_fmt(mt):>15}  {_fmt(st):>9}"
        )
    lines.append("")

    # RMSE improvement table
    lines += [f"  RF vs {CUSTOM_MODEL_LABEL} RMSE improvement (positive = {CUSTOM_MODEL_LABEL} better)", "  " + "-" * 56]
    rf_rmse: Dict[int, float] = {}
    cm_rmse: Dict[int, float] = {}
    for (method, ber), g in sorted(groups_rmse.items()):
        mp, _ = _mean_std(g[METRIC_PLAIN])
        if mp is not None:
            if method == "rf":
                rf_rmse[ber] = mp
            elif method == CUSTOM_MODEL_LABEL:
                cm_rmse[ber] = mp

    lines.append(f"  {'BER':>5}  {'RF RMSE':>12}  {CUSTOM_MODEL_LABEL+' RMSE':>18}  {'Δ RMSE':>12}  {'% improv':>10}")
    lines.append("  " + "-" * 66)
    for ber in sorted(set(rf_rmse) | set(cm_rmse)):
        rf_v = rf_rmse.get(ber)
        cm_v = cm_rmse.get(ber)
        if rf_v is not None and cm_v is not None:
            delta = rf_v - cm_v
            pct = 100.0 * delta / rf_v if rf_v != 0 else float("nan")
            lines.append(
                f"  {ber:>5}  {_fmt(rf_v):>12}  "
                f"{_fmt(cm_v):>18}  "
                f"{_fmt(delta):>12}  {pct:>9.2f}%"
            )
    lines.append("")

    # ── Section 2: Residuals ───────────────────────────────────────────────────
    lines += ["SECTION 2: Residual Distribution (pred - true, aggregated over reps)", "-" * 76]
    res_groups: Dict[Tuple[str, int], Dict[str, List[float]]] = {}
    stat_keys_disp = ["mean", "std", "p05", "p25", "p75", "p95", "rmse"]
    for method, rows in all_residual_rows.items():
        for r in rows:
            key = (method, int(r["ber"]))
            g = res_groups.setdefault(key, {k: [] for k in stat_keys_disp})
            for k in stat_keys_disp:
                v = _safe_float(r.get(k))
                if v is not None:
                    g[k].append(v)

    hdr2 = (f"{'Method':<14} {'BER':>5}  {'mean':>10}  {'std':>10}  "
            f"{'p05':>10}  {'p25':>10}  {'p75':>10}  {'p95':>10}  {'rmse':>10}")
    lines.append(hdr2)
    lines.append("-" * 76)
    for (method, ber), g in sorted(res_groups.items()):
        row_vals = {k: (np.mean(g[k]) if g[k] else None) for k in stat_keys_disp}
        lines.append(
            f"{method:<14} {ber:>5}  "
            f"{_fmt(row_vals['mean'], 4):>10}  "
            f"{_fmt(row_vals['std'], 4):>10}  "
            f"{_fmt(row_vals['p05'], 4):>10}  "
            f"{_fmt(row_vals['p25'], 4):>10}  "
            f"{_fmt(row_vals['p75'], 4):>10}  "
            f"{_fmt(row_vals['p95'], 4):>10}  "
            f"{_fmt(row_vals['rmse'], 4):>10}"
        )
    lines.append("")

    # ── Section 3: Bit error rates (group summary) ─────────────────────────────
    lines += ["SECTION 3: Bit-Error Rates by IEEE 754 Group (mean over reps)", "-" * 76]
    lines.append("  bit_00=sign  |  bit_01-08=exponent  |  bit_09-31=mantissa")
    lines.append("")

    hdr3 = (f"{'Method':<14} {'BER':>5}  {'sign_BER':>10}  "
            f"{'exp_BER':>10}  {'mantissa_BER':>14}  {'overall_BER':>12}")
    lines.append(hdr3)
    lines.append("-" * 76)

    for method in sorted(all_ber_bit_errors.keys()):
        for ber in sorted(all_ber_bit_errors[method].keys()):
            rep_arrays = all_ber_bit_errors[method][ber]
            if not rep_arrays:
                continue
            mean_bits = np.stack(rep_arrays, axis=0).mean(axis=0)
            s_err, e_err, m_err = _group_avg_bit_error(mean_bits)
            overall = float(mean_bits.mean())
            lines.append(
                f"{method:<14} {ber:>5}  "
                f"{s_err:>10.6f}  {e_err:>10.6f}  {m_err:>14.6f}  {overall:>12.6f}"
            )
    lines.append("")

    # Bit-error improvement table
    lines += [f"  RF vs {CUSTOM_MODEL_LABEL} Bit-Error Improvement by Group (positive = {CUSTOM_MODEL_LABEL} better)",
              "  " + "-" * 60]
    lines.append(f"  {'BER':>5}  {'Δ sign':>10}  {'Δ exponent':>12}  {'Δ mantissa':>12}  {'Δ overall':>12}")
    lines.append("  " + "-" * 60)

    rf_bits: Dict[int, np.ndarray] = {}
    cm_bits: Dict[int, np.ndarray] = {}
    for method in all_ber_bit_errors:
        for ber, rep_arrays in all_ber_bit_errors[method].items():
            if not rep_arrays:
                continue
            mean_bits = np.stack(rep_arrays, axis=0).mean(axis=0)
            if method == "rf":
                rf_bits[ber] = mean_bits
            elif method == CUSTOM_MODEL_LABEL:
                cm_bits[ber] = mean_bits

    for ber in sorted(set(rf_bits) | set(cm_bits)):
        if ber in rf_bits and ber in cm_bits:
            delta = rf_bits[ber] - cm_bits[ber]
            ds, de, dm = _group_avg_bit_error(delta)
            do = float(delta.mean())
            lines.append(
                f"  {ber:>5}  {ds:>10.6f}  {de:>12.6f}  {dm:>12.6f}  {do:>12.6f}"
            )
    lines.append("")

    # ── Section 4: Full 32-bit error table ────────────────────────────────────
    lines += ["SECTION 4: Full 32-Bit Error Rate Table (mean over reps)", "-" * 76]
    lines.append("  Layout: [sign][exp x8][mantissa x23]  (bit_00=MSB)")
    lines.append("")

    for method in sorted(all_ber_bit_errors.keys()):
        lines.append(f"  Method: {method.upper()}")
        sign_hdr = "S"
        exp_hdr  = "E" * 8
        man_hdr  = "M" * 23
        bit_hdr  = f"  BER | {sign_hdr} {exp_hdr} {man_hdr}"
        lines.append(bit_hdr)
        lines.append("  " + "-" * (7 + 32 * 7))

        for ber in sorted(all_ber_bit_errors[method].keys()):
            rep_arrays = all_ber_bit_errors[method][ber]
            if not rep_arrays:
                continue
            mean_bits = np.stack(rep_arrays, axis=0).mean(axis=0)
            bit_strs = [f"{v:.4f}" for v in mean_bits]
            lines.append(f"  {ber:>3} | " + " ".join(bit_strs))
        lines.append("")

    lines += ["=" * 76, "END OF SUMMARY", "=" * 76]
    return "\n".join(lines)


def build_summary_markdown(
    all_rows: List[Dict],
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]],
    all_residual_rows: Dict[str, List[Dict]],
    repeats: int,
    seed: int,
    eval_bers: List[int],
) -> str:
    lines = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines += [
        "# EXP7 Final Results Summary",
        f"",
        f"**Generated:** {ts}  ",
        f"**Repeats:** {repeats}  |  **Seed:** {seed}  |  **BERs:** {eval_bers}",
        "",
        "---",
        "",
    ]

    # ── RMSE ──────────────────────────────────────────────────────────────────
    lines += [
        "## 1. RMSE (mean ± std over repeats)",
        "",
        "| Method | BER | mean_rmse | std | mean_rmse_trim5 | std |",
        "|--------|-----|----------:|----:|----------------:|----:|",
    ]

    groups_rmse: Dict[Tuple[str, int], Dict[str, List]] = {}
    for r in all_rows:
        key = (str(r["method"]), int(r["ber"]))
        g = groups_rmse.setdefault(key, {METRIC_PLAIN: [], METRIC_TRIM: []})
        g[METRIC_PLAIN].append(_safe_float(r.get(METRIC_PLAIN)))
        g[METRIC_TRIM].append(_safe_float(r.get(METRIC_TRIM)))

    for (method, ber), g in sorted(groups_rmse.items()):
        mp, sp = _mean_std(g[METRIC_PLAIN])
        mt, st = _mean_std(g[METRIC_TRIM])
        lines.append(
            f"| {method} | {ber} | {_fmt(mp)} | {_fmt(sp)} | {_fmt(mt)} | {_fmt(st)} |"
        )

    lines += ["", f"### RF vs {CUSTOM_MODEL_LABEL} RMSE Improvement", ""]
    lines += [
        "| BER | RF RMSE | custom_model RMSE | Δ RMSE | % Improvement |",
        "|-----|--------:|------------------:|-------:|--------------:|",
    ]
    rf_rmse: Dict[int, float] = {}
    cm_rmse: Dict[int, float] = {}
    for (method, ber), g in sorted(groups_rmse.items()):
        mp, _ = _mean_std(g[METRIC_PLAIN])
        if mp is not None:
            if method == "rf":
                rf_rmse[ber] = mp
            elif method == CUSTOM_MODEL_LABEL:
                cm_rmse[ber] = mp

    for ber in sorted(set(rf_rmse) | set(cm_rmse)):
        rf_v = rf_rmse.get(ber)
        cm_v = cm_rmse.get(ber)
        if rf_v is not None and cm_v is not None:
            delta = rf_v - cm_v
            pct = 100.0 * delta / rf_v if rf_v != 0 else float("nan")
            lines.append(
                f"| {ber} | {_fmt(rf_v)} | {_fmt(cm_v)} | {_fmt(delta)} | {pct:.2f}% |"
            )
    lines.append("")

    # ── Residuals ──────────────────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "## 2. Residual Distribution (pred − true, mean over files/reps)",
        "",
        "| Method | BER | mean | std | p05 | p25 | p75 | p95 | RMSE |",
        "|--------|-----|-----:|----:|----:|----:|----:|----:|-----:|",
    ]

    stat_keys_disp = ["mean", "std", "p05", "p25", "p75", "p95", "rmse"]
    res_groups: Dict[Tuple[str, int], Dict[str, List[float]]] = {}
    for method, rows in all_residual_rows.items():
        for r in rows:
            key = (method, int(r["ber"]))
            g = res_groups.setdefault(key, {k: [] for k in stat_keys_disp})
            for k in stat_keys_disp:
                v = _safe_float(r.get(k))
                if v is not None:
                    g[k].append(v)

    for (method, ber), g in sorted(res_groups.items()):
        rv = {k: (float(np.mean(g[k])) if g[k] else None) for k in stat_keys_disp}
        lines.append(
            f"| {method} | {ber} | "
            f"{_fmt(rv['mean'],4)} | {_fmt(rv['std'],4)} | "
            f"{_fmt(rv['p05'],4)} | {_fmt(rv['p25'],4)} | "
            f"{_fmt(rv['p75'],4)} | {_fmt(rv['p95'],4)} | "
            f"{_fmt(rv['rmse'],4)} |"
        )
    lines.append("")

    # ── Bit-error group summary ────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "## 3. Bit-Error Rates by IEEE 754 Group (mean over reps)",
        "",
        "> `bit_00` = sign | `bit_01–08` = exponent | `bit_09–31` = mantissa",
        "",
        "| Method | BER | Sign BER | Exponent BER | Mantissa BER | Overall BER |",
        "|--------|-----|---------:|-------------:|-------------:|------------:|",
    ]

    for method in sorted(all_ber_bit_errors.keys()):
        for ber in sorted(all_ber_bit_errors[method].keys()):
            rep_arrays = all_ber_bit_errors[method][ber]
            if not rep_arrays:
                continue
            mean_bits = np.stack(rep_arrays, axis=0).mean(axis=0)
            s_err, e_err, m_err = _group_avg_bit_error(mean_bits)
            overall = float(mean_bits.mean())
            lines.append(
                f"| {method} | {ber} | {s_err:.6f} | {e_err:.6f} | {m_err:.6f} | {overall:.6f} |"
            )

    lines += [
        "",
        f"### RF vs {CUSTOM_MODEL_LABEL} Bit-Error Improvement by Group",
        "",
        "| BER | Δ Sign | Δ Exponent | Δ Mantissa | Δ Overall |",
        "|-----|-------:|-----------:|-----------:|----------:|",
    ]
    rf_bits: Dict[int, np.ndarray] = {}
    cm_bits: Dict[int, np.ndarray] = {}
    for method in all_ber_bit_errors:
        for ber, rep_arrays in all_ber_bit_errors[method].items():
            if not rep_arrays:
                continue
            mean_bits = np.stack(rep_arrays, axis=0).mean(axis=0)
            if method == "rf":
                rf_bits[ber] = mean_bits
            elif method == CUSTOM_MODEL_LABEL:
                cm_bits[ber] = mean_bits

    for ber in sorted(set(rf_bits) | set(cm_bits)):
        if ber in rf_bits and ber in cm_bits:
            delta = rf_bits[ber] - cm_bits[ber]
            ds, de, dm = _group_avg_bit_error(delta)
            do = float(delta.mean())
            lines.append(f"| {ber} | {ds:.6f} | {de:.6f} | {dm:.6f} | {do:.6f} |")
    lines.append("")

    # ── Full 32-bit table ──────────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "## 4. Full 32-Bit Error Rate Table (mean over reps)",
        "",
        "> Column layout: `[sign]` `[exp×8]` `[mantissa×23]` — `bit_00` = MSB (sign bit)",
        "",
    ]

    for method in sorted(all_ber_bit_errors.keys()):
        lines.append(f"### Method: {method.upper()}")
        lines.append("")

        hdr_cells = ["Method", "BER"] + BIT_NAMES
        group_row = ["", ""]
        for i, name in enumerate(BIT_NAMES):
            if i == 0:
                group_row.append("S")
            elif 1 <= i <= 8:
                group_row.append("E")
            else:
                group_row.append("M")

        lines.append("| " + " | ".join(hdr_cells) + " |")
        lines.append("| " + " | ".join(group_row) + " |")
        lines.append("|" + "|".join(["---"] * len(hdr_cells)) + "|")

        for ber in sorted(all_ber_bit_errors[method].keys()):
            rep_arrays = all_ber_bit_errors[method][ber]
            if not rep_arrays:
                continue
            mean_bits = np.stack(rep_arrays, axis=0).mean(axis=0)
            bit_cells = [f"{v:.4f}" for v in mean_bits]
            lines.append(f"| {method} | {ber} | " + " | ".join(bit_cells) + " |")
        lines.append("")

    lines += ["---", "", "*End of EXP7 Summary*", ""]
    return "\n".join(lines)


# ── tiny file-writing utilities ────────────────────────────────────────────────

def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="EXP7: RF vs custom_model final comparison on a shared frozen eval set."
    )

    # paths
    ap.add_argument("--base_yaml", required=True, help="Base CNN YAML for exp_runner.")
    ap.add_argument("--noise_dir", required=True, help="Root dir containing noise files.")
    ap.add_argument("--clean_dir", required=True, help="Root dir containing clean files.")
    ap.add_argument("--out_root", default=os.path.join("results", "exp7", "final"))
    ap.add_argument("--manifest", default=None,
                    help="Path to existing eval_manifest.json to reuse.")

    # eval manifest
    ap.add_argument("--eval_bers", type=int, nargs="+", default=[10, 20, 30, 40])
    ap.add_argument("--eval_n_per_ber", type=int, default=100)

    # repeat / seed
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--repeats", type=int, default=5)

    # RF config
    ap.add_argument("--train_bers", type=int, nargs="+", default=[10, 20, 30, 40])
    ap.add_argument("--train_noise_types", nargs="+", default=["uniform", "burst", "mixed"])
    ap.add_argument("--max_train_windows", type=int, default=256)
    ap.add_argument("--rf_estimators", type=int, default=300)
    ap.add_argument("--rf_max_depth", type=int, default=None)
    ap.add_argument("--rf_min_samples_leaf", type=int, default=1)
    ap.add_argument("--receptive_field", type=int, default=FIXED_RECEPTIVE_FIELD)

    # custom_model / runner config
    ap.add_argument("--gpus", type=str, default=None)
    ap.add_argument("--skip_mlp", action="store_true")
    ap.add_argument("--skip_rf", action="store_true")
    ap.add_argument(
        "--eval_only",
        action="store_true",
        help=(
            "Skip all training. For RF: load serialized rf_model.joblib from "
            "each rep dir under <out_root>/rf/rep{i}/. "
            "For custom_model: load mlp_weights.h5 (or best.weights.h5) from "
            "each rep dir under <out_root>/custom_model/rep{i}/. "
            "Useful for re-running analysis after a ModelBuilder failure without "
            "repeating ~290 min of training per rep."
        ),
    )

    # Histogram bins
    ap.add_argument("--n_histogram_bins", type=int, default=100)

    # everything after `--` forwarded verbatim to exp_runner.py
    ap.add_argument("runner_args", nargs=argparse.REMAINDER)

    args = ap.parse_args()

    runner_args = list(args.runner_args or [])
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    base_yaml = Path(args.base_yaml)
    if not args.skip_mlp:
        if not RUNNER_PATH.exists():
            print(f"[EXP7] ERROR: exp_runner.py not found at {RUNNER_PATH}")
            return 2
        if not base_yaml.exists():
            print(f"[EXP7] ERROR: base_yaml not found: {base_yaml}")
            return 2

    print("=" * 72)
    print("EXP7: Final RF vs custom_model comparison")
    print("=" * 72)
    print(f"  out_root:         {out_root.resolve()}")
    print(f"  noise_dir:        {args.noise_dir}")
    print(f"  clean_dir:        {args.clean_dir}")
    print(f"  eval_bers:        {args.eval_bers}")
    print(f"  eval_n_per_ber:   {args.eval_n_per_ber}")
    print(f"  seed:             {args.seed}")
    print(f"  repeats:          {args.repeats}")
    print(f"  receptive_field:  {args.receptive_field}")
    print(f"  skip_rf:          {args.skip_rf}")
    print(f"  skip_mlp:         {args.skip_mlp}")
    if runner_args:
        print(f"  runner_args:      {' '.join(runner_args)}")
    print("=" * 72)

    # ── Step 1: build or load the shared eval manifest ───────────────────────
    if args.manifest:
        manifest_path = Path(args.manifest)
        print(f"\n[EXP7] Loading existing eval manifest: {manifest_path}")
        manifest = load_manifest(manifest_path)
    else:
        print("\n[EXP7] Building shared eval manifest ...")
        manifest = build_eval_manifest(
            noise_dir=args.noise_dir,
            eval_bers=args.eval_bers,
            eval_n_per_ber=args.eval_n_per_ber,
            seed=args.seed,
        )
        manifest_path = out_root / "eval_manifest.json"
        save_manifest(manifest, manifest_path)

    for b, files in sorted(manifest.items()):
        print(f"[EXP7]   BER{b:>3}: {len(files)} files")

    # Accumulators
    all_rows: List[Dict] = []
    all_residual_rows: Dict[str, List[Dict]] = {"rf": [], CUSTOM_MODEL_LABEL: []}
    all_ber_bit_errors: Dict[str, Dict[int, List[np.ndarray]]] = {
        "rf": {}, CUSTOM_MODEL_LABEL: {}
    }

    t_total = time.time()

    # ── Step 2: RF repeats ────────────────────────────────────────────────────
    if not args.skip_rf:
        print(f"\n[EXP7] {'='*28} RF BASELINE {'='*28}")
        for rep in range(args.repeats):
            rep_seed = args.seed + rep
            print(f"\n[EXP7/RF] --- Repeat {rep+1}/{args.repeats}  seed={rep_seed} ---")
            rf_out = out_root / "rf" / f"rep{rep}"
            rf_out.mkdir(parents=True, exist_ok=True)

            t0 = time.time()

            if args.eval_only:
                # Load existing serialized model instead of retraining
                rf_model_path = rf_out / "rf_model.joblib"
                if not rf_model_path.exists():
                    print(f"[EXP7/RF] --eval_only: no serialized model at {rf_model_path}, skipping rep {rep}.")
                    continue
                print(f"[EXP7/RF] --eval_only: loading model from {rf_model_path}")
                try:
                    model = load_rf_model(rf_model_path)
                except Exception as e:
                    print(f"[EXP7/RF] ERROR loading model rep {rep}: {e}")
                    continue
            else:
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
                    print(f"[EXP7/RF] ERROR training rep {rep}: {e}")
                    continue

                # Serialize RF model
                try:
                    save_rf_model(model, rf_out)
                except Exception as e:
                    print(f"[EXP7/RF] WARNING: could not serialize model: {e}")

            per_file, per_ber, residual_rows, ber_bit_errors = eval_rf_on_manifest(
                model=model,
                manifest=manifest,
                clean_dir=args.clean_dir,
                receptive_field=args.receptive_field,
                n_histogram_bins=args.n_histogram_bins,
            )

            # Per-rep CSVs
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
            write_bit_error_rate_csv(ber_bit_errors, rf_out / "bit_error_rate_per_ber.csv", method="rf")

            _write_json(rf_out / "effective_args.json", {
                "rep": rep, "seed": rep_seed,
                "train_bers": args.train_bers,
                "train_noise_types": args.train_noise_types,
                "max_train_windows": args.max_train_windows,
                "rf_estimators": args.rf_estimators,
                "rf_max_depth": args.rf_max_depth,
                "receptive_field": args.receptive_field,
                "eval_manifest": str(manifest_path),
            })

            elapsed = time.time() - t0
            print(f"[EXP7/RF] rep {rep+1} done  elapsed={elapsed/60:.1f}m")

            # Accumulate for global summary
            for row in per_ber:
                all_rows.append({
                    "method": "rf", "rep": rep, "seed": rep_seed,
                    "ber": row["ber"],
                    METRIC_PLAIN: row[METRIC_PLAIN],
                    METRIC_TRIM: row[METRIC_TRIM],
                })
            all_residual_rows["rf"].extend(residual_rows)
            for ber, errors in ber_bit_errors.items():
                all_ber_bit_errors["rf"].setdefault(ber, []).append(errors)

    # ── Step 3: custom_model repeats ──────────────────────────────────────────
    if not args.skip_mlp:
        lbl = CUSTOM_MODEL_LABEL.upper()
        print(f"\n[EXP7] {'='*28} {lbl} {'='*28}")
        for rep in range(args.repeats):
            rep_seed = args.seed + rep
            print(f"\n[EXP7/{lbl}] --- Repeat {rep+1}/{args.repeats}  seed={rep_seed} ---")
            cm_out = out_root / CUSTOM_MODEL_LABEL / f"rep{rep}"

            if args.eval_only:
                # Skip training; locate weights already on disk from the prior run.
                # Priority: archived mlp_weights.h5 first, then recursive best.weights.h5 search.
                archived = cm_out / "mlp_weights.h5"
                if archived.exists():
                    weights_path = archived
                    print(f"[EXP7/{lbl}] --eval_only: using archived weights {weights_path}")
                else:
                    weights_path = _find_best_weights(cm_out)
                    if weights_path is None:
                        print(f"[EXP7/{lbl}] --eval_only: no weights found under {cm_out}, skipping rep {rep}.")
                        continue
                    print(f"[EXP7/{lbl}] --eval_only: found weights {weights_path}")
            else:
                # 3a: Train via exp_runner subprocess
                rep_dir = run_mlp_rep(
                    base_yaml=base_yaml,
                    out_dir=cm_out,
                    seed=rep_seed,
                    gpus=args.gpus,
                    manifest=manifest,
                    runner_args=runner_args,
                )

                if rep_dir is None:
                    print(f"[EXP7/{lbl}] WARNING: exp_runner failed for rep {rep}, skipping.")
                    continue

                # 3b: Locate best weights written by exp_runner
                weights_path = _find_best_weights(rep_dir)
                if weights_path is None:
                    print(f"[EXP7/{lbl}] WARNING: no weights found under {rep_dir}, skipping post-hoc eval.")
                    continue

                # Archive a copy of the weights
                archived_weights = cm_out / "mlp_weights.h5"
                _copy_or_symlink_weights(weights_path, archived_weights)

            # 3c: Post-hoc eval on shared manifest (Option B)
            try:
                per_file, per_ber, residual_rows, ber_bit_errors = eval_mlp_on_manifest(
                    weights_path=weights_path,
                    manifest=manifest,
                    clean_dir=args.clean_dir,
                    receptive_field=args.receptive_field,
                    n_histogram_bins=args.n_histogram_bins,
                )
            except Exception as e:
                print(f"[EXP7/{lbl}] ERROR in post-hoc eval rep {rep}: {e}")
                import traceback; traceback.print_exc()
                continue

            # Per-rep CSVs
            _write_csv(
                cm_out / "eval_per_file.csv",
                ["method", "ber", "file", "rmse", "n_windows", "T"],
                per_file,
            )
            _write_csv(
                cm_out / "eval_per_ber.csv",
                ["method", "ber", METRIC_PLAIN, METRIC_TRIM, "n_files"],
                per_ber,
            )
            _write_csv(
                cm_out / "residuals_per_file.csv",
                ["method", "ber", "file", "mean", "std", "median",
                 "p05", "p25", "p75", "p95", "rmse", "n"],
                residual_rows,
            )
            write_bit_error_rate_csv(
                ber_bit_errors, cm_out / "bit_error_rate_per_ber.csv", method=CUSTOM_MODEL_LABEL
            )

            # Accumulate for global summary
            for row in per_ber:
                all_rows.append({
                    "method": CUSTOM_MODEL_LABEL, "rep": rep, "seed": rep_seed,
                    "ber": row["ber"],
                    METRIC_PLAIN: row[METRIC_PLAIN],
                    METRIC_TRIM: row[METRIC_TRIM],
                })
            all_residual_rows[CUSTOM_MODEL_LABEL].extend(residual_rows)
            for ber, errors in ber_bit_errors.items():
                all_ber_bit_errors[CUSTOM_MODEL_LABEL].setdefault(ber, []).append(errors)

    # ── Step 4: global CSVs ───────────────────────────────────────────────────
    if all_rows:
        p1 = write_all_runs_csv(out_root, all_rows)
        p2 = write_summary_by_method_ber(out_root, all_rows)
        p3 = write_summary_by_method(out_root, all_rows)
        p4 = write_global_bit_error_rates(out_root, all_ber_bit_errors)
        p5 = write_global_residual_summary(out_root, all_residual_rows)
        print(f"\n[EXP7] Saved: {p1}")
        print(f"[EXP7] Saved: {p2}")
        print(f"[EXP7] Saved: {p3}")
        print(f"[EXP7] Saved: {p4}")
        print(f"[EXP7] Saved: {p5}")
    else:
        print("\n[EXP7] WARNING: no results collected.")

    # ── Step 5: human-readable summary ───────────────────────────────────────
    summary_txt = build_summary_text(
        all_rows=all_rows,
        all_ber_bit_errors=all_ber_bit_errors,
        all_residual_rows=all_residual_rows,
        repeats=args.repeats,
        seed=args.seed,
        eval_bers=args.eval_bers,
    )
    summary_md = build_summary_markdown(
        all_rows=all_rows,
        all_ber_bit_errors=all_ber_bit_errors,
        all_residual_rows=all_residual_rows,
        repeats=args.repeats,
        seed=args.seed,
        eval_bers=args.eval_bers,
    )

    txt_path = out_root / "exp7_summary.txt"
    md_path  = out_root / "exp7_summary.md"
    txt_path.write_text(summary_txt, encoding="utf-8")
    md_path.write_text(summary_md, encoding="utf-8")

    print(f"\n[EXP7] Saved: {txt_path}")
    print(f"[EXP7] Saved: {md_path}")

    print("\n")
    print(summary_txt)

    elapsed_total = time.time() - t_total
    print(f"\n[EXP7] DONE — total elapsed: {elapsed_total/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())