#!/usr/bin/env python3
"""
experiments/baselines.py
----------------------------------------------------------------------

Baselines for Exp1 (u32 bit-window denoising).

Methods:
  - identity: center float from noisy bits
  - bitmean: mean of k adjacent BIT frames around center -> threshold >0.5 -> decode to float
  - median: median filter over noisy float window
  - kf: constant-velocity Kalman filter forward pass
  - rts: RTS smoother (forward+backward)
  - rf: RandomForestRegressor mapping noisy float window -> clean center float

CRITICAL FIX (2026-01-11):
- data_processing.loader.load_one_pair_by_paths() returns a variable number of values
  in this repo. We normalize its return into (X,Y,meta) robustly.

CRITICAL:
- This repo's load_one_pair_by_paths requires `receptive_field` positional arg.
  We infer it from CLI (default 33) and pass it to every load call.

NEW (2026-01-21):
- Added `bitmean` baseline:
    averages k adjacent time steps in BIT space per-bit, thresholds >0.5 to bits,
    then decodes to float.
- RF training selection is now NON-DETERMINISTIC:
    - training file picks are random (not tied to --seed)
    - windows within a picked file are randomly sampled (not top-of-file slices)
  (Evaluation file selection remains deterministic given --seed for fairness.)

Outputs:
  results/exp1/baselines/<run_name>/
    effective_args.json
    eval_per_file.csv
    eval_per_ber.csv
"""

from __future__ import annotations

import os
import re
import sys
import csv
import json
import math
import time
import argparse
import hashlib
import random
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any

import numpy as np

try:
    import tensorflow as tf
    tf.config.run_functions_eagerly(False)
except Exception:
    tf = None

# ----------------------------------------------------------------------
# Ensure repo root on sys.path
# ----------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Repo loader / decode
try:
    from data_processing.loader import load_one_pair_by_paths
except Exception as e:
    load_one_pair_by_paths = None
    _LOAD_IMPORT_ERR = e

try:
    from data_processing.bit_utils import tensor_to_float
except Exception as e:
    tensor_to_float = None
    _TENSOR_TO_FLOAT_IMPORT_ERR = e

# Optional sklearn for RF
try:
    from sklearn.ensemble import RandomForestRegressor
except Exception:
    RandomForestRegressor = None

try:
    import pandas as pd
except Exception:
    pd = None


# ---------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------
def _require_repo():
    if load_one_pair_by_paths is None:
        raise ImportError(
            "Failed to import data_processing.loader.load_one_pair_by_paths. "
            f"Original error: {_LOAD_IMPORT_ERR}"
        )
    if tf is None:
        raise ImportError("TensorFlow is required.")
    if tensor_to_float is None:
        raise ImportError(
            "Failed to import data_processing.bit_utils.tensor_to_float. "
            f"Original error: {_TENSOR_TO_FLOAT_IMPORT_ERR}"
        )


def _require_sklearn():
    if RandomForestRegressor is None:
        raise ImportError(
            "scikit-learn import failed. Install it to use RF baseline: pip install scikit-learn"
        )


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        if p:
            os.makedirs(p, exist_ok=True)


# ---------------------------------------------------------------------
# Robust loader normalization
# ---------------------------------------------------------------------
def _is_ndarray_like(x: Any) -> bool:
    return isinstance(x, np.ndarray) or (tf is not None and tf.is_tensor(x))


def _is_pair_like(x: Any) -> bool:
    return isinstance(x, (tuple, list)) and len(x) == 2


def _normalize_loader_return(ret: Any) -> Tuple[np.ndarray, np.ndarray, Any]:
    """
    Normalize load_one_pair_by_paths(...) return into (X, Y, meta).

    Supports common patterns seen across repo iterations:
      1) ((X,Y), enc_cfg)
      2) (X, Y, enc_cfg)
      3) ((X,Y), enc_cfg, extra)
      4) (X, Y)
      5) ((X,Y),)

    If we cannot confidently normalize, we raise with a descriptive error.
    """
    meta = None

    # If already a (X,Y) tuple/list
    if _is_pair_like(ret) and _is_ndarray_like(ret[0]) and _is_ndarray_like(ret[1]):
        return ret[0], ret[1], meta

    if isinstance(ret, (tuple, list)):
        L = len(ret)

        # Case: ((X,Y), meta)
        if L >= 1 and _is_pair_like(ret[0]):
            a0 = ret[0]
            if _is_ndarray_like(a0[0]) and _is_ndarray_like(a0[1]):
                X, Y = a0[0], a0[1]
                meta = ret[1:] if L > 1 else None
                if isinstance(meta, tuple) and len(meta) == 1:
                    meta = meta[0]
                return X, Y, meta

        # Case: (X, Y, meta...) where first two are arrays
        if L >= 2 and _is_ndarray_like(ret[0]) and _is_ndarray_like(ret[1]):
            X, Y = ret[0], ret[1]
            meta = ret[2:] if L > 2 else None
            if isinstance(meta, tuple) and len(meta) == 1:
                meta = meta[0]
            return X, Y, meta

        # Case: single element which is (X,Y)
        if L == 1 and _is_pair_like(ret[0]) and _is_ndarray_like(ret[0][0]) and _is_ndarray_like(ret[0][1]):
            return ret[0][0], ret[0][1], None

    raise RuntimeError(
        "Could not normalize load_one_pair_by_paths return.\n"
        f"Type={type(ret)}\n"
        f"Repr={repr(ret)[:500]}"
    )


# ---------------------------------------------------------------------
# Decode helpers
# ---------------------------------------------------------------------
def _sanitize_floats(a: np.ndarray) -> np.ndarray:
    """
    Replace NaN/Inf with 0.0 so metrics don't become NaN and pandas 'count' stays correct.
    """
    a = np.asarray(a, dtype=np.float64)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, copy=False)


def bits_windows_to_float_series(X_bits: np.ndarray) -> np.ndarray:
    """
    (N,T,32) -> (N,T) floats using repo tensor_to_float.
    """
    _require_repo()
    X_bits = np.asarray(X_bits)
    if X_bits.ndim != 3 or X_bits.shape[-1] != 32:
        raise ValueError(f"Expected (N,T,32), got {X_bits.shape}")
    N, T, _ = X_bits.shape
    flat = X_bits.reshape(-1, 32)
    f = np.asarray(tensor_to_float(tf.convert_to_tensor(flat))).reshape(N, T)
    f = _sanitize_floats(f)
    return f


def decode_centers_from_bits(X_bits: np.ndarray, centers: List[int]) -> np.ndarray:
    _require_repo()
    X_bits = np.asarray(X_bits)
    if X_bits.ndim != 3 or X_bits.shape[-1] != 32:
        raise ValueError(f"Expected (N,T,32), got {X_bits.shape}")
    N, T, _ = X_bits.shape
    centers = [int(c) for c in centers]
    for c in centers:
        if c < 0 or c >= T:
            raise ValueError(f"center {c} out of range [0,{T-1}]")
    gathered = X_bits[:, centers, :].reshape(-1, 32)
    f = np.asarray(tensor_to_float(tf.convert_to_tensor(gathered))).reshape(N, len(centers))
    f = _sanitize_floats(f)
    return f


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    pred = _sanitize_floats(pred)
    true = _sanitize_floats(true)
    if pred.shape != true.shape:
        raise ValueError(f"RMSE shape mismatch: pred {pred.shape} vs true {true.shape}")
    d = pred - true
    return float(np.sqrt(np.mean(d * d)))


# ---------------------------------------------------------------------
# Identity / Median
# ---------------------------------------------------------------------
def predict_identity_from_bits(X_bits: np.ndarray, centers: List[int]) -> np.ndarray:
    return decode_centers_from_bits(X_bits, centers)


def predict_median_filter_from_bits(X_bits: np.ndarray, centers: List[int], kernel: int = 9) -> np.ndarray:
    Xf = bits_windows_to_float_series(X_bits)
    N, T = Xf.shape
    k = int(kernel)
    if k <= 0:
        raise ValueError("median kernel must be >=1")
    if k % 2 == 0:
        k += 1
    r = k // 2
    out = np.empty((N, len(centers)), dtype=np.float64)
    for j, c in enumerate([int(x) for x in centers]):
        lo = max(0, c - r)
        hi = min(T, c + r + 1)
        out[:, j] = np.median(Xf[:, lo:hi], axis=1)
    return out


# ---------------------------------------------------------------------
# Bit-mean (k-adjacent) baseline
# ---------------------------------------------------------------------
def predict_bitmean_k_from_bits(X_bits: np.ndarray, centers: List[int], k: int = 5) -> np.ndarray:
    """
    For each requested center c:
      - take k adjacent time steps around c (clipped at edges)
      - mean per-bit across that time span (N,32) in [0,1]
      - threshold to bits: 1 if mean>0.5 else 0
      - decode thresholded bits back to float (tensor_to_float)

    Returns (N, len(centers)) floats.
    """
    _require_repo()
    X_bits = np.asarray(X_bits)
    if X_bits.ndim != 3 or X_bits.shape[-1] != 32:
        raise ValueError(f"Expected (N,T,32), got {X_bits.shape}")

    N, T, _ = X_bits.shape
    centers = [int(c) for c in centers]
    for c in centers:
        if c < 0 or c >= T:
            raise ValueError(f"center {c} out of range [0,{T-1}]")

    kk = int(k)
    if kk <= 0:
        raise ValueError("bitmean_k must be >= 1")
    if kk % 2 == 0:
        kk += 1
    r = kk // 2

    Xf = X_bits.astype(np.float32, copy=False)
    out_bits = np.empty((N, len(centers), 32), dtype=np.float32)

    for j, c in enumerate(centers):
        lo = max(0, c - r)
        hi = min(T, c + r + 1)
        m = np.mean(Xf[:, lo:hi, :], axis=1)  # (N,32)
        out_bits[:, j, :] = (m > 0.5).astype(np.float32)

    flat = out_bits.reshape(-1, 32)
    y = np.asarray(tensor_to_float(tf.convert_to_tensor(flat))).reshape(N, len(centers))
    y = _sanitize_floats(y)
    return y


# ---------------------------------------------------------------------
# Kalman / RTS
# ---------------------------------------------------------------------
@dataclass
class Kalman1DParams:
    dt: float = 0.5
    sigma_a: float = 1.0
    sigma_z: float = 5.0
    p0_var: float = 1e6
    v0_var: float = 1e6


def _make_F_Q(params: Kalman1DParams) -> Tuple[np.ndarray, np.ndarray, float]:
    dt = float(params.dt)
    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    q = float(params.sigma_a) ** 2
    Q = q * np.array([[dt**4 / 4.0, dt**3 / 2.0],
                      [dt**3 / 2.0, dt**2]], dtype=np.float64)
    R = float(params.sigma_z) ** 2
    return F, Q, R


def _inv2x2_batch(M: np.ndarray) -> np.ndarray:
    a = M[:, 0, 0]
    b = M[:, 0, 1]
    c = M[:, 1, 0]
    d = M[:, 1, 1]
    det = a * d - b * c
    det = np.where(np.abs(det) < 1e-18, 1e-18, det)
    inv = np.empty_like(M)
    inv[:, 0, 0] = d / det
    inv[:, 0, 1] = -b / det
    inv[:, 1, 0] = -c / det
    inv[:, 1, 1] = a / det
    return inv


def kalman_forward_positions(z: np.ndarray, params: Kalman1DParams) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"Expected (N,T), got {z.shape}")
    N, T = z.shape
    if T == 0:
        return np.zeros((N, 0), dtype=np.float64)

    F, Q, R = _make_F_Q(params)

    x = np.zeros((N, 2), dtype=np.float64)
    x[:, 0] = z[:, 0]
    x[:, 1] = 0.0

    P = np.zeros((N, 2, 2), dtype=np.float64)
    P[:, 0, 0] = float(params.p0_var)
    P[:, 1, 1] = float(params.v0_var)

    out = np.empty((N, T), dtype=np.float64)

    for t in range(T):
        if t > 0:
            x = x @ F.T
            P = (F[None, :, :] @ P @ F.T[None, :, :]) + Q[None, :, :]

        y = z[:, t] - x[:, 0]
        S = P[:, 0, 0] + R
        K0 = P[:, 0, 0] / S
        K1 = P[:, 1, 0] / S

        x[:, 0] = x[:, 0] + K0 * y
        x[:, 1] = x[:, 1] + K1 * y

        P00 = (1.0 - K0) * P[:, 0, 0]
        P01 = (1.0 - K0) * P[:, 0, 1]
        P10 = P[:, 1, 0] - K1 * P[:, 0, 0]
        P11 = P[:, 1, 1] - K1 * P[:, 0, 1]
        P[:, 0, 0] = P00
        P[:, 0, 1] = P01
        P[:, 1, 0] = P10
        P[:, 1, 1] = P11

        out[:, t] = x[:, 0]

    return out


def kalman_rts_positions(z: np.ndarray, params: Kalman1DParams) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"Expected (N,T), got {z.shape}")
    N, T = z.shape
    if T == 0:
        return np.zeros((N, 0), dtype=np.float64)

    F, Q, R = _make_F_Q(params)

    xf = np.zeros((N, T, 2), dtype=np.float64)
    Pf = np.zeros((N, T, 2, 2), dtype=np.float64)
    xp = np.zeros((N, T, 2), dtype=np.float64)
    Pp = np.zeros((N, T, 2, 2), dtype=np.float64)

    x = np.zeros((N, 2), dtype=np.float64)
    x[:, 0] = z[:, 0]
    x[:, 1] = 0.0

    P = np.zeros((N, 2, 2), dtype=np.float64)
    P[:, 0, 0] = float(params.p0_var)
    P[:, 1, 1] = float(params.v0_var)

    for t in range(T):
        if t == 0:
            xp[:, t, :] = x
            Pp[:, t, :, :] = P
        else:
            x = x @ F.T
            P = (F[None, :, :] @ P @ F.T[None, :, :]) + Q[None, :, :]
            xp[:, t, :] = x
            Pp[:, t, :, :] = P

        y = z[:, t] - x[:, 0]
        S = P[:, 0, 0] + R
        K0 = P[:, 0, 0] / S
        K1 = P[:, 1, 0] / S

        x[:, 0] = x[:, 0] + K0 * y
        x[:, 1] = x[:, 1] + K1 * y

        P00 = (1.0 - K0) * P[:, 0, 0]
        P01 = (1.0 - K0) * P[:, 0, 1]
        P10 = P[:, 1, 0] - K1 * P[:, 0, 0]
        P11 = P[:, 1, 1] - K1 * P[:, 0, 1]
        P[:, 0, 0] = P00
        P[:, 0, 1] = P01
        P[:, 1, 0] = P10
        P[:, 1, 1] = P11

        xf[:, t, :] = x
        Pf[:, t, :, :] = P

    xs = np.zeros_like(xf)
    Ps = np.zeros_like(Pf)
    xs[:, -1, :] = xf[:, -1, :]
    Ps[:, -1, :, :] = Pf[:, -1, :, :]

    Ft = F.T[None, :, :]
    for t in range(T - 2, -1, -1):
        invPp = _inv2x2_batch(Pp[:, t + 1, :, :])
        C = (Pf[:, t, :, :] @ Ft) @ invPp
        delta = xs[:, t + 1, :] - xp[:, t + 1, :]
        xs[:, t, :] = xf[:, t, :] + np.einsum("nij,nj->ni", C, delta)
        diffP = Ps[:, t + 1, :, :] - Pp[:, t + 1, :, :]
        Ps[:, t, :, :] = Pf[:, t, :, :] + (C @ diffP @ np.transpose(C, (0, 2, 1)))

    return xs[:, :, 0]


def predict_kf_from_bits(X_bits: np.ndarray, centers: List[int], params: Kalman1DParams) -> np.ndarray:
    z = bits_windows_to_float_series(X_bits)
    z = _sanitize_floats(z)
    x = kalman_forward_positions(z, params)
    centers = [int(c) for c in centers]
    return x[:, centers]


def predict_rts_from_bits(X_bits: np.ndarray, centers: List[int], params: Kalman1DParams) -> np.ndarray:
    z = bits_windows_to_float_series(X_bits)
    z = _sanitize_floats(z)
    x = kalman_rts_positions(z, params)
    centers = [int(c) for c in centers]
    return x[:, centers]


# ---------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------
@dataclass
class RFParams:
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 1
    n_jobs: int = -1
    random_state: int = 1337
    center_index: Optional[int] = None
    feature_mode: str = "window"  # window | window_d1


def _rf_features(x: np.ndarray, mode: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mode = str(mode).lower().strip()
    if mode == "window":
        return x
    if mode == "window_d1":
        d1 = np.diff(x, axis=1)
        return np.concatenate([x, d1], axis=1)
    raise ValueError(f"Unknown RF feature_mode='{mode}'")


def fit_rf_from_bits(X_bits: np.ndarray, Y_bits: np.ndarray, centers: List[int], params: RFParams) -> Any:
    _require_sklearn()
    Xf = bits_windows_to_float_series(X_bits)
    Xfeat = _rf_features(Xf, params.feature_mode)

    c = int(params.center_index) if params.center_index is not None else int(centers[0])
    y = decode_centers_from_bits(Y_bits, [c]).reshape(-1)

    model = RandomForestRegressor(
        n_estimators=int(params.n_estimators),
        max_depth=params.max_depth,
        min_samples_leaf=int(params.min_samples_leaf),
        n_jobs=int(params.n_jobs),
        random_state=int(params.random_state),
    )
    model.fit(Xfeat, y)
    return model


def predict_rf_from_bits(model: Any, X_bits: np.ndarray, params: RFParams) -> np.ndarray:
    Xf = bits_windows_to_float_series(X_bits)
    Xfeat = _rf_features(Xf, params.feature_mode)
    yhat = np.asarray(model.predict(Xfeat), dtype=np.float64).reshape(-1, 1)
    return yhat


# ---------------------------------------------------------------------
# Discovery (npz-first)
# ---------------------------------------------------------------------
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


def _stable_pick(paths: List[str], seed: int, ber: int, tag: str) -> str:
    h = hashlib.sha256(f"{seed}|{ber}|{tag}".encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "big") % len(paths)
    return paths[idx]


def _filter_noise_type(paths: List[str], noise_type: str) -> List[str]:
    nt = str(noise_type).lower().strip()
    if not nt:
        return paths
    token = f"_{nt}_"
    out = [p for p in paths if token in os.path.basename(p).lower()]
    return out if out else paths


def _pick_noise_exact(noise_dir: str, ber: int, seed: int, tag: str, noise_type: Optional[str]) -> str:
    exts, _ = _prefer_npz(noise_dir)
    files = _walk_noise(noise_dir, exts)
    cand = [p for p in files if _extract_ber(os.path.basename(p)) == int(ber)]
    if not cand:
        raise FileNotFoundError(f"No files for BER{ber} under {noise_dir}")
    if noise_type:
        cand = _filter_noise_type(cand, noise_type)
    return _stable_pick(sorted(cand), seed=seed, ber=int(ber), tag=tag + (f"_{noise_type}" if noise_type else ""))


def _pick_noise_random(noise_dir: str, ber: int, noise_type: Optional[str]) -> str:
    """
    Non-deterministically choose a noise file for the given BER (and noise_type if provided).
    Not tied to --seed.
    """
    exts, _ = _prefer_npz(noise_dir)
    files = _walk_noise(noise_dir, exts)
    cand = [p for p in files if _extract_ber(os.path.basename(p)) == int(ber)]
    if not cand:
        raise FileNotFoundError(f"No files for BER{ber} under {noise_dir}")
    if noise_type:
        cand = _filter_noise_type(cand, noise_type)
    return random.choice(cand)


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


# ---------------------------------------------------------------------
# Centers + RF default
# ---------------------------------------------------------------------
def _default_receptive_field(_centers_mode: str) -> int:
    return 33


def compute_centers(T: int, mode: str, ao_k: int, ao_stride: int) -> List[int]:
    mode = str(mode).lower().strip()
    if mode == "single":
        return [int(T // 2)]
    if mode == "aoo":
        k = int(max(1, ao_k))
        stride = int(max(1, ao_stride))
        mid = int(T // 2)
        centers = [mid + (i - (k // 2)) * stride for i in range(k)]
        centers = [int(np.clip(c, 0, T - 1)) for c in centers]
        return centers
    raise ValueError("centers_mode must be 'single' or 'aoo'")


# ---------------------------------------------------------------------
# Method dispatch
# ---------------------------------------------------------------------
def _predict(method: str,
             X_bits: np.ndarray,
             centers: List[int],
             median_kernel: int,
             kf_params: Kalman1DParams,
             rf_model: Any,
             rf_params: RFParams,
             bitmean_k: int) -> np.ndarray:
    m = str(method).lower().strip()
    if m == "identity":
        return predict_identity_from_bits(X_bits, centers)
    if m == "bitmean":
        return predict_bitmean_k_from_bits(X_bits, centers, k=int(bitmean_k))
    if m == "median":
        return predict_median_filter_from_bits(X_bits, centers, kernel=median_kernel)
    if m == "kf":
        return predict_kf_from_bits(X_bits, centers, kf_params)
    if m == "rts":
        return predict_rts_from_bits(X_bits, centers, kf_params)
    if m == "rf":
        if rf_model is None:
            raise RuntimeError("RF requested but rf_model is None.")
        return predict_rf_from_bits(rf_model, X_bits, rf_params)
    raise ValueError(f"Unknown method '{method}'")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    _require_repo()

    ap = argparse.ArgumentParser()
    ap.add_argument("--noise_dir", required=True)
    ap.add_argument("--clean_dir", required=True)
    ap.add_argument("--out_root", default=os.path.join("results", "exp1", "baselines"))
    ap.add_argument("--run_name", default=None)

    ap.add_argument("--methods", nargs="+", default=["identity", "bitmean", "median", "kf", "rts", "rf"])

    ap.add_argument("--train_bers", type=int, nargs="+", default=[10, 20, 30, 40])
    ap.add_argument("--train_noise_types", nargs="+", default=["uniform", "burst", "mixed"])

    ap.add_argument("--eval_bers", type=int, nargs="+", default=[10, 20, 30, 40])
    ap.add_argument("--eval_n_per_ber", type=int, default=10)

    ap.add_argument("--max_train_windows", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)

    ap.add_argument("--centers_mode", choices=["single", "aoo"], default="single")
    ap.add_argument("--ao_k", type=int, default=4)
    ap.add_argument("--ao_stride", type=int, default=33)

    ap.add_argument("--receptive_field", type=int, default=None,
                    help="Passed to load_one_pair_by_paths(..., receptive_field). Default 33.")

    ap.add_argument("--median_kernel", type=int, default=9)
    ap.add_argument("--bitmean_k", type=int, default=5,
                    help="For method=bitmean: k adjacent observations to average in bit-space before thresholding.")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--sigma_a", type=float, default=1.0)
    ap.add_argument("--sigma_z", type=float, default=5.0)

    ap.add_argument("--rf_estimators", type=int, default=300)
    ap.add_argument("--rf_max_depth", type=int, default=None)
    ap.add_argument("--rf_min_samples_leaf", type=int, default=1)
    ap.add_argument("--rf_feature_mode", choices=["window", "window_d1"], default="window")

    args = ap.parse_args()

    run_name = args.run_name or f"baselines_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = os.path.join(args.out_root, run_name)
    ensure_dirs(out_dir)

    rf = int(args.receptive_field) if args.receptive_field is not None else _default_receptive_field(args.centers_mode)

    eff = dict(vars(args))
    eff["receptive_field_effective"] = rf
    with open(os.path.join(out_dir, "effective_args.json"), "w", encoding="utf-8") as f:
        json.dump(eff, f, indent=2, sort_keys=True)

    print("=" * 80)
    print("BASELINES RUN CONFIGURATION")
    print("=" * 80)
    print(f"noise_dir: {os.path.abspath(args.noise_dir)}")
    print(f"clean_dir: {os.path.abspath(args.clean_dir)}")
    print(f"out: {os.path.abspath(out_dir)}")
    print(f"methods: {args.methods}")
    print(f"train_bers: {args.train_bers}")
    print(f"train_noise_types: {args.train_noise_types}")
    print(f"max_train_windows (RF): {args.max_train_windows}")
    print(f"eval_bers: {args.eval_bers}")
    print(f"eval_n_per_ber: {args.eval_n_per_ber}")
    print(f"repeats: {args.repeats}")
    print(f"seed: {args.seed}")
    print(f"centers_mode: {args.centers_mode} (ao_k={args.ao_k}, ao_stride={args.ao_stride})")
    print(f"receptive_field: {rf}")
    print(f"bitmean_k: {int(args.bitmean_k)}")
    print("=" * 80)
    print()

    base_seed = int(args.seed)
    np.random.seed(base_seed)
    tf.random.set_seed(base_seed)

    # Keep python's RNG not fixed so RF training file choice is non-deterministic.
    # (Evaluation sampling remains deterministic via numpy RandomState in _eval_map.)

    kf_params = Kalman1DParams(dt=float(args.dt), sigma_a=float(args.sigma_a), sigma_z=float(args.sigma_z))

    rf_params = RFParams(
        n_estimators=int(args.rf_estimators),
        max_depth=args.rf_max_depth,
        min_samples_leaf=int(args.rf_min_samples_leaf),
        n_jobs=-1,
        random_state=int(base_seed),
        center_index=None,
        feature_mode=str(args.rf_feature_mode),
    )

    methods = [m.lower().strip() for m in args.methods]
    do_rf = ("rf" in methods)

    def _load_pair(noise_path: str) -> Tuple[np.ndarray, np.ndarray]:
        clean_path = _clean_from_npz(noise_path, args.clean_dir) if noise_path.endswith(".npz") else None
        ret = load_one_pair_by_paths(noise_path, clean_path, rf)
        X, Y, _meta = _normalize_loader_return(ret)

        # convert tf.Tensor -> np.ndarray
        if tf is not None and tf.is_tensor(X):
            X = X.numpy()
        if tf is not None and tf.is_tensor(Y):
            Y = Y.numpy()

        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim != 3 or X.shape[-1] != 32:
            raise ValueError(f"Loaded X shape {X.shape} not (N,T,32) from {os.path.basename(noise_path)}")
        if Y.shape != X.shape:
            raise ValueError(f"Loaded Y shape {Y.shape} != X shape {X.shape} from {os.path.basename(noise_path)}")
        return X, Y

    def _fit_rf_for_repeat(rep_seed: int) -> Tuple[Any, RFParams]:
        if not do_rf:
            return None, rf_params

        try:
            _require_sklearn()
        except Exception as e:
            print(f"[WARN] RF disabled (sklearn missing): {e}")
            return None, rf_params

        chosen: List[Tuple[int, str, str]] = []
        for ber in args.train_bers:
            for nt in args.train_noise_types:
                # NON-DETERMINISTIC file pick:
                p = _pick_noise_random(args.noise_dir, ber=int(ber), noise_type=nt)
                chosen.append((int(ber), str(nt), p))

        X_list, Y_list = [], []
        total = 0
        T_ref = None

        for ber, nt, p in chosen:
            try:
                Xb, Yb = _load_pair(p)
                if T_ref is None:
                    T_ref = int(Xb.shape[1])
                elif int(Xb.shape[1]) != int(T_ref):
                    print(f"[WARN] RF train skip (T mismatch): {os.path.basename(p)} T={Xb.shape[1]} expected {T_ref}")
                    continue

                remaining = int(args.max_train_windows) - total
                if remaining <= 0:
                    break

                take = min(len(Xb), remaining)
                if take <= 0:
                    continue

                # NON-DETERMINISTIC window sampling:
                if take < len(Xb):
                    idx = np.random.default_rng().choice(len(Xb), size=take, replace=False)
                    X_take = Xb[idx]
                    Y_take = Yb[idx]
                else:
                    X_take = Xb
                    Y_take = Yb

                X_list.append(X_take)
                Y_list.append(Y_take)
                total += take
                print(f"[INFO] RF train add: {os.path.basename(p)} (BER{ber} {nt}) windows={take} total={total}")

            except Exception as e:
                print(f"[WARN] RF train skip: {os.path.basename(p)} ({e})")

        if total <= 0:
            print("[WARN] RF training assembled 0 windows; continuing without RF baseline.")
            return None, rf_params

        Xtr = np.concatenate(X_list, axis=0).astype(np.float32, copy=False)
        Ytr = np.concatenate(Y_list, axis=0).astype(np.float32, copy=False)

        T = int(Xtr.shape[1])
        centers = compute_centers(T, args.centers_mode, args.ao_k, args.ao_stride)

        rp = RFParams(**vars(rf_params))
        rp.random_state = int(rep_seed)  # still control tree RNG per repeat
        rp.center_index = int(centers[0])

        print(f"[INFO] Fitting RF: windows={len(Xtr)} T={T} target_center={rp.center_index} feature_mode={rp.feature_mode}")
        model = fit_rf_from_bits(Xtr, Ytr, centers, rp)
        return model, rp

    def _eval_map(seed_val: int) -> Dict[int, List[str]]:
        exts, _ = _prefer_npz(args.noise_dir)
        all_files = _walk_noise(args.noise_dir, exts)
        by_ber: Dict[int, List[str]] = {}
        eval_bers_set = {int(x) for x in args.eval_bers}
        for p in all_files:
            b = _extract_ber(os.path.basename(p))
            if b is None:
                continue
            if int(b) in eval_bers_set:
                by_ber.setdefault(int(b), []).append(p)
        for b in by_ber:
            by_ber[b].sort()

        out: Dict[int, List[str]] = {}
        for b in args.eval_bers:
            b = int(b)
            files = by_ber.get(b, [])
            if not files:
                out[b] = []
                continue
            rng = np.random.RandomState(int(seed_val) ^ (b * 1009))
            n = min(int(args.eval_n_per_ber), len(files))
            idx = rng.choice(len(files), size=n, replace=False)
            out[b] = [files[i] for i in sorted(idx)]
        return out

    rows: List[Dict[str, Any]] = []
    t0 = time.time()

    for rep in range(int(args.repeats)):
        rep_seed = int(base_seed + rep)
        print()
        print("=" * 80)
        print(f"[REPEAT {rep+1}/{args.repeats}] seed={rep_seed}")
        print("=" * 80)

        rf_model, rf_params_rep = _fit_rf_for_repeat(rep_seed)
        if rf_model is None and "rf" in methods:
            print("[WARN] RF method requested but RF model is unavailable; RF will be skipped during eval.")

        files_map = _eval_map(rep_seed)

        for ber in sorted(files_map.keys()):
            files = files_map[ber]
            if not files:
                print(f"[WARN] No eval files for BER{ber}")
                continue

            print(f"\n--- Evaluating BER {ber} ({len(files)} files) ---")
            for p in files:
                try:
                    Xb, Yb = _load_pair(p)
                    T = int(Xb.shape[1])
                    centers = compute_centers(T, args.centers_mode, args.ao_k, args.ao_stride)

                    y_true_centers = decode_centers_from_bits(Yb, centers)

                    for m in methods:
                        if m == "rf" and rf_model is None:
                            continue

                        y_pred = _predict(
                            m,
                            Xb,
                            centers,
                            int(args.median_kernel),
                            kf_params,
                            rf_model,
                            rf_params_rep,
                            int(args.bitmean_k),
                        )

                        if m == "rf":
                            y_true = decode_centers_from_bits(Yb, [int(rf_params_rep.center_index)])
                        else:
                            y_true = y_true_centers

                        val = rmse(y_pred, y_true)
                        rows.append({
                            "repeat": rep,
                            "seed": rep_seed,
                            "method": m,
                            "ber": int(ber),
                            "file": os.path.basename(p),
                            "rmse": float(val),
                            "n_windows": int(Xb.shape[0]),
                            "T": int(T),
                            "K_centers": int(y_true.shape[1]),
                            "receptive_field": int(rf),
                        })

                    print(f"    {os.path.basename(p)}: OK")

                except Exception as e:
                    print(f"[ERR] Failed evaluating {os.path.basename(p)}: {e}")

    if not rows:
        print("[WARN] No results produced.")
        return

    per_file_csv = os.path.join(out_dir, "eval_per_file.csv")
    per_ber_csv = os.path.join(out_dir, "eval_per_ber.csv")

    fieldnames = ["repeat", "seed", "method", "ber", "file", "rmse", "n_windows", "T", "K_centers", "receptive_field"]
    with open(per_file_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[SAVED] {per_file_csv}")

    if pd is not None:
        df = pd.DataFrame(rows)
        grp = df.groupby(["method", "ber"])["rmse"].agg(["count", "mean", "std", "min", "max"]).reset_index()
        grp.to_csv(per_ber_csv, index=False)
        print(f"[SAVED] {per_ber_csv}")
        print("\n[SUMMARY] Per-BER RMSE:")
        print(grp.to_string(index=False))
    else:
        agg: Dict[Tuple[str, int], List[float]] = {}
        for r in rows:
            agg.setdefault((r["method"], int(r["ber"])), []).append(float(r["rmse"]))
        with open(per_ber_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["method", "ber", "count", "mean", "std", "min", "max"])
            w.writeheader()
            for (m, b), vals in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1])):
                n = len(vals)
                mean = sum(vals) / n
                var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
                w.writerow({
                    "method": m,
                    "ber": b,
                    "count": n,
                    "mean": mean,
                    "std": math.sqrt(var),
                    "min": min(vals),
                    "max": max(vals),
                })
        print(f"[SAVED] {per_ber_csv}")

    dt = time.time() - t0
    print(f"\n[DONE] Baselines complete. Elapsed: {dt/60:.1f} min  Output: {out_dir}")


if __name__ == "__main__":
    main()
