#!/usr/bin/env python3
"""
experiments/exp4_recurrent_inference.py
----------------------------------------------------------------------
EXP4: Recurrent trajectory-level inference using winning Exp3 MLP-256 models

Purpose
-------
Given the 5 winning models from:
    results/exp3/z_size_sweep_full/rep*/z256_decodermlp_s*/<run_stamp>/

Evaluate whether trajectory-level recurrent inference improves denoising over
standard single-pass inference.

Methods compared
----------------
1) single_pass
2) recurrent_sequential
3) recurrent_hot_to_cold
4) recurrent_cold_to_hot

Definitions
-----------
- Model predicts per-bit clean probabilities p(bit=1) for center observation.
- Given noisy bit x in {0,1}, estimated flip-prob is:
      P(flip) = |p - x|
- Observation heat:
      heat_t = mean_j |p_tj - x_tj|
- Recurrent inference updates a working trajectory in-place. When an index t
  is visited, its prediction replaces the current observation, and future
  windows use the most up-to-date trajectory.
- Residual at time t:
      residual_t = pred_value_t - clean_value_t

Two-GPU design
--------------
This script is optimized for multi-GPU use by parallelizing across independent
winning models, not by mirroring one model across GPUs.

Parent mode:
- discovers winning models
- shards them across requested GPUs
- launches one worker subprocess per GPU
- merges worker CSV outputs into final experiment CSVs

Worker mode:
- pins itself to one GPU using CUDA_VISIBLE_DEVICES
- evaluates only its assigned model indices

Outputs
-------
<out_root_rel>/
  discovered_models.csv
  exp4_runs.csv
  exp4_per_ber.csv
  exp4_by_method.csv
  exp4_by_model.csv
  exp4_by_method_ber.csv

  exp4_residuals_per_traj.csv
  exp4_residuals_by_method.csv
  exp4_residuals_by_ber_method.csv
  exp4_residuals_by_model_ber_method.csv

  exp4_deltas_vs_single_pass.csv
  exp4_deltas_by_ber_method.csv
  exp4_deltas_by_model_ber_method.csv

  worker_gpu0/
    exp4_runs.csv
    exp4_residuals_per_traj.csv
    exp4_deltas_vs_single_pass.csv
    ...
  worker_gpu1/
    ...

  model_*/
    ber_10/
      examples/
      metrics/

Examples
--------
Smoke, single process:
TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
python3 experiments/exp4_recurrent_inference.py \
  --exp3_root results/exp3/z_size_sweep_full \
  --out_root_rel results/exp4/recurrent_inference_smoke \
  --bers 10 20 30 40 \
  --max_models 5 \
  --smoke \
  --save_examples

Smoke, two GPUs:
TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
python3 experiments/exp4_recurrent_inference.py \
  --exp3_root results/exp3/z_size_sweep_full \
  --out_root_rel results/exp4/recurrent_inference_smoke \
  --bers 10 20 30 40 \
  --max_models 5 \
  --smoke \
  --save_examples \
  --gpus 0,1

Full, two GPUs:
TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
python3 experiments/exp4_recurrent_inference.py \
  --exp3_root results/exp3/z_size_sweep_full \
  --out_root_rel results/exp4/recurrent_inference_full \
  --bers 10 20 30 40 \
  --max_models 5 \
  --eval_n_per_ber 100 \
  --save_examples \
  --gpus 0,1
----------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Headless plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Constants / repo root
# ============================================================

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_BERS = [10, 20, 30, 40]
METHODS = [
    "single_pass",
    "recurrent_sequential",
    "recurrent_hot_to_cold",
    "recurrent_cold_to_hot",
]
WIN_LEN_DEFAULT = 257
BITS_PER_OBS = 32


# ============================================================
# Data structures
# ============================================================

@dataclass
class ModelRef:
    rep: int
    seed: int
    model_dir: Path
    ckpt_path: Path
    effective_config: Path
    run_name: str


@dataclass
class TrajectorySample:
    traj_id: str
    ber: int
    noisy_bits: np.ndarray
    clean_bits: np.ndarray


@dataclass
class EvalRecord:
    model_name: str
    rep: int
    seed: int
    ber: int
    traj_id: str
    method: str
    rmse: float
    rmse_trim5_proxy: float
    value_min: float
    value_max: float
    n_total: int
    n_finite: int
    n_invalid: int


@dataclass
class ResidualRecord:
    model_name: str
    rep: int
    seed: int
    ber: int
    traj_id: str
    method: str
    n_total: int
    n_finite: int
    n_invalid: int
    residual_mean: float
    residual_std: float
    residual_mae: float
    residual_median_abs: float
    residual_min: float
    residual_max: float
    residual_p05: float
    residual_p95: float


@dataclass
class DeltaRecord:
    model_name: str
    rep: int
    seed: int
    ber: int
    traj_id: str
    method: str
    delta_rmse_vs_single_pass: float
    delta_residual_mae_vs_single_pass: float
    improved_vs_single_pass: int


# ============================================================
# Generic helpers
# ============================================================

def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def mean(xs: Sequence[float]) -> Optional[float]:
    ys = [float(x) for x in xs if math.isfinite(float(x))]
    return None if not ys else float(sum(ys) / len(ys))


def std(xs: Sequence[float]) -> Optional[float]:
    ys = [float(x) for x in xs if math.isfinite(float(x))]
    n = len(ys)
    if n == 0:
        return None
    if n == 1:
        return 0.0
    m = sum(ys) / n
    return float((sum((x - m) ** 2 for x in ys) / (n - 1)) ** 0.5)


def quantile_trimmed_mean(xs: Sequence[float], trim_frac: float = 0.05) -> Optional[float]:
    ys = [float(x) for x in xs if math.isfinite(float(x))]
    if not ys:
        return None
    ys = sorted(ys)
    n = len(ys)
    k = int(math.floor(n * trim_frac))
    if 2 * k >= n:
        return float(sum(ys) / n)
    ys = ys[k:n-k]
    return float(sum(ys) / len(ys))


def fmt_float(v: Any) -> str:
    try:
        x = float(v)
        return "" if not math.isfinite(x) else f"{x:.8f}"
    except Exception:
        return ""


def sliding_window_center(arr: np.ndarray, center: int, win_len: int) -> np.ndarray:
    T, B = arr.shape
    assert B == BITS_PER_OBS
    half_left = win_len // 2
    half_right = win_len - half_left

    start = center - half_left
    end = center + half_right

    out = np.zeros((win_len, B), dtype=arr.dtype)

    src_start = max(0, start)
    src_end = min(T, end)

    dst_start = src_start - start
    dst_end = dst_start + (src_end - src_start)

    if src_end > src_start:
        out[dst_start:dst_end] = arr[src_start:src_end]
    return out


def build_all_windows(arr: np.ndarray, win_len: int) -> np.ndarray:
    """
    Build centered zero-padded windows for every timestep.
    arr: (T,32)
    returns: (T,win_len,32)
    """
    T, B = arr.shape
    assert B == BITS_PER_OBS
    half_left = win_len // 2
    half_right = win_len - half_left

    padded = np.pad(arr, ((half_left, half_right - 1), (0, 0)), mode="constant", constant_values=0)
    s0, s1 = padded.strides
    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=(T, win_len, B),
        strides=(s0, s0, s1),
        writeable=False,
    )
    return np.asarray(windows)


def infer_window_len_from_config(config: Dict[str, Any], model=None) -> int:
    if isinstance(config, dict):
        for key in ("receptive_field", "T", "seq_len", "window_len", "window_size", "input_timesteps"):
            try:
                v = config.get(key, None)
                if v is not None:
                    W = int(v)
                    if W > 0:
                        return W
            except Exception:
                pass

        data_cfg = config.get("data", {}) or {}
        if isinstance(data_cfg, dict):
            for key in ("receptive_field", "T", "seq_len", "window_len", "window_size", "input_timesteps"):
                try:
                    v = data_cfg.get(key, None)
                    if v is not None:
                        W = int(v)
                        if W > 0:
                            return W
                except Exception:
                    pass

    try:
        ish = getattr(model, "input_shape", None)
        if isinstance(ish, (list, tuple)) and len(ish) >= 3:
            W = int(ish[1])
            if W > 0:
                return W
    except Exception:
        pass

    return 257


# ============================================================
# Bit/float conversion helpers
# ============================================================

def bits_to_uint32_row(bits_row: np.ndarray) -> np.uint32:
    bits_row = np.asarray(bits_row).astype(np.uint8).reshape(-1)
    assert bits_row.size == 32
    val = 0
    for b in bits_row:
        val = (val << 1) | int(b)
    return np.uint32(val)


def uint32_to_float32(u: np.uint32) -> np.float32:
    return np.array([u], dtype=np.uint32).view(np.float32)[0]


def bits_to_float32_row(bits_row: np.ndarray) -> np.float32:
    return uint32_to_float32(bits_to_uint32_row(bits_row))


def bits_matrix_to_float_series(bits: np.ndarray) -> np.ndarray:
    return np.array([bits_to_float32_row(bits[t]) for t in range(bits.shape[0])], dtype=np.float32)


def rmse_from_values(pred_vals: np.ndarray, true_vals: np.ndarray) -> Tuple[float, int, int, int]:
    pred_vals = np.asarray(pred_vals, dtype=np.float64)
    true_vals = np.asarray(true_vals, dtype=np.float64)
    mask = np.isfinite(pred_vals) & np.isfinite(true_vals)
    n_total = int(len(pred_vals))
    n_finite = int(np.sum(mask))
    n_invalid = int(n_total - n_finite)
    if n_finite == 0:
        return float("inf"), n_total, n_finite, n_invalid
    diff = pred_vals[mask] - true_vals[mask]
    return float(np.sqrt(np.mean(diff ** 2))), n_total, n_finite, n_invalid


# ============================================================
# File / trajectory loading helpers
# ============================================================

def _get_noise_clean_dirs_from_config(config: Dict[str, Any]) -> Tuple[str, str]:
    noise_dir = ""
    clean_dir = ""

    if isinstance(config, dict):
        paths = config.get("paths", {}) or {}
        if isinstance(paths, dict):
            noise_dir = str(paths.get("noise_dir", "") or "")
            clean_dir = str(paths.get("clean_dir", "") or "")
        noise_dir = noise_dir or str(config.get("noise_dir", "") or "")
        clean_dir = clean_dir or str(config.get("clean_dir", "") or "")

    def _abs(p: str) -> str:
        if not p:
            return p
        return p if os.path.isabs(p) else os.path.abspath(os.path.join(REPO_ROOT, p))

    return _abs(noise_dir), _abs(clean_dir)


def _read_eval_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(dict(row))
    return rows


def _first_present(row: Dict[str, str], keys: List[str]) -> str:
    for k in keys:
        v = row.get(k, "")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _resolve_existing_path(
    p: str,
    *,
    noise_dir: str,
    clean_dir: str,
    base_dir: Optional[str] = None,
) -> str:
    if not p:
        return ""

    if os.path.isabs(p) and os.path.exists(p):
        return p

    candidates = [
        p,
        os.path.join(noise_dir, p) if noise_dir else "",
        os.path.join(clean_dir, p) if clean_dir else "",
        os.path.join(base_dir, p) if base_dir else "",
        os.path.join(REPO_ROOT, p),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)

    base = os.path.basename(p)
    if base:
        for root in (noise_dir, clean_dir, base_dir, REPO_ROOT):
            if root and os.path.isdir(root):
                hit = glob.glob(os.path.join(root, "**", base), recursive=True)
                if hit:
                    return os.path.abspath(hit[0])

    return ""


def _find_matching_clean(noisy_npz_path: str, clean_dir: str) -> str:
    if not clean_dir or not os.path.isdir(clean_dir):
        return ""

    noisy_base = os.path.splitext(os.path.basename(noisy_npz_path))[0]
    stem1 = re.sub(r"_BER\d+$", "", noisy_base)
    stem2 = re.sub(r"_(burst|mixed|uniform)$", "", stem1)

    stems: List[str] = []
    for s in (stem1, stem2):
        if s and s not in stems:
            stems.append(s)

    exts = [".csv_clean.gz", ".csv.gz", ".csv", ".npz"]

    for s in stems:
        for ext in exts:
            p = os.path.join(clean_dir, f"{s}{ext}")
            if os.path.exists(p):
                return os.path.abspath(p)

    for s in stems:
        for ext in exts:
            pat = os.path.join(clean_dir, "**", f"{s}*{ext}")
            hits = glob.glob(pat, recursive=True)
            if hits:
                hits.sort()
                return os.path.abspath(hits[0])

    return ""


def _unpack_u32_to_Tx32(u32: np.ndarray) -> np.ndarray:
    u = np.asarray(u32, dtype=np.uint32).reshape(-1)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)[None, :]
    bits = ((u[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)
    return bits


def _as_Tx32_bits(arr: np.ndarray) -> Optional[np.ndarray]:
    if not isinstance(arr, np.ndarray):
        return None

    if arr.ndim == 3:
        if arr.shape[-1] == 32:
            return _as_Tx32_bits(arr[0])
        if arr.shape[1] == 32:
            return _as_Tx32_bits(arr[0].T)
        return None

    if arr.ndim == 2:
        if arr.shape[1] == 32:
            return arr.astype(np.uint8, copy=False)
        if arr.shape[0] == 32:
            return arr.T.astype(np.uint8, copy=False)
        return None

    if arr.ndim == 1:
        if arr.dtype in (np.uint32, np.int32):
            return _unpack_u32_to_Tx32(arr.astype(np.uint32, copy=False))
        if arr.dtype == np.float32:
            return _unpack_u32_to_Tx32(arr.view(np.uint32))
        if arr.dtype == np.float64:
            return _unpack_u32_to_Tx32(arr.astype(np.float32).view(np.uint32))
        return None

    return None


def _load_bits_from_npz(npz_path: str) -> Optional[np.ndarray]:
    data = np.load(npz_path, allow_pickle=False)
    keys_priority = [
        "noisy_bits", "clean_bits", "pred_bits",
        "bits", "x_bits", "y_bits",
        "u32", "x_u32", "y_u32",
        "noisy", "clean", "x", "y",
        "traj", "trajectory",
    ]
    for k in keys_priority:
        if k in data:
            tx32 = _as_Tx32_bits(data[k])
            if tx32 is not None:
                return tx32
    for k in data.files:
        tx32 = _as_Tx32_bits(data[k])
        if tx32 is not None:
            return tx32
    return None


def _load_bits_from_csv(csv_path: str) -> Optional[np.ndarray]:
    def _read_text(p: str) -> str:
        if p.endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
                return f.read()
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    try:
        txt = _read_text(csv_path)
    except Exception:
        return None

    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return None

    has_header = any(c.isalpha() for c in lines[0])
    start = 1 if has_header else 0

    vals = []
    for ln in lines[start:]:
        parts = [p.strip() for p in ln.split(",")]
        picked = None
        for p in parts:
            try:
                picked = float(p)
                break
            except Exception:
                continue
        if picked is None:
            continue
        vals.append(picked)

    if not vals:
        return None

    f32 = np.asarray(vals, dtype=np.float32)
    u32 = f32.view(np.uint32)
    return _unpack_u32_to_Tx32(u32)


def _load_bits_any(path: str) -> Optional[np.ndarray]:
    if path.endswith(".npz"):
        return _load_bits_from_npz(path)
    return _load_bits_from_csv(path)


def _extract_row_ber(row: Dict[str, str]) -> Optional[int]:
    for k in ("ber", "BER", "noise_ber"):
        if k in row and str(row[k]).strip():
            try:
                return int(float(str(row[k]).strip()))
            except Exception:
                pass
    return None


# ============================================================
# Exp3 model discovery
# ============================================================

def discover_exp3_mlp256_models(exp3_root: Path, max_models: int = 5) -> List[ModelRef]:
    refs: List[ModelRef] = []

    rep_dirs = sorted([p for p in exp3_root.glob("rep*") if p.is_dir()])
    for rep_dir in rep_dirs:
        m_rep = re.match(r"rep(\d+)", rep_dir.name)
        rep_idx = int(m_rep.group(1)) if m_rep else -1

        for run_dir in sorted(rep_dir.glob("z256_decodermlp_s*")):
            if not run_dir.is_dir():
                continue

            m_seed = re.search(r"_s(\d+)$", run_dir.name)
            seed = int(m_seed.group(1)) if m_seed else -1

            stamped_runs = [p for p in run_dir.iterdir() if p.is_dir()]
            if not stamped_runs:
                continue

            stamped = sorted(stamped_runs)[-1]
            ckpt = stamped / "ckpt" / "best.weights.h5"
            eff = stamped / "effective_config.json"
            if ckpt.exists() and eff.exists():
                refs.append(
                    ModelRef(
                        rep=rep_idx,
                        seed=seed,
                        model_dir=stamped,
                        ckpt_path=ckpt,
                        effective_config=eff,
                        run_name=run_dir.name,
                    )
                )

    refs = sorted(refs, key=lambda r: (r.rep, r.seed))
    return refs[:max_models]


def write_discovered_models_csv(path: Path, model_refs: List[ModelRef]) -> None:
    safe_mkdir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["rep", "seed", "run_name", "model_dir", "ckpt_path", "effective_config"],
        )
        w.writeheader()
        for mr in model_refs:
            w.writerow(
                {
                    "rep": mr.rep,
                    "seed": mr.seed,
                    "run_name": mr.run_name,
                    "model_dir": str(mr.model_dir),
                    "ckpt_path": str(mr.ckpt_path),
                    "effective_config": str(mr.effective_config),
                }
            )


# ============================================================
# Repo-dependent integration hooks
# ============================================================

def load_effective_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_model_from_effective_config(effective_cfg: Dict[str, Any]):
    from experiments.core.environment import setup_environment
    from experiments.data.file_discovery import FileDiscovery
    from experiments.builders.model_builder import ModelBuilder

    setup_environment()

    noise_dir, clean_dir = _get_noise_clean_dirs_from_config(effective_cfg)
    file_discovery = FileDiscovery(
        noise_dir=noise_dir,
        clean_dir=clean_dir,
        config=effective_cfg,
    )
    init_data = file_discovery.get_init_data()

    model_builder = ModelBuilder(effective_cfg, init_data)
    vae = model_builder.build()
    return vae


def _extract_probs_from_predict_output(y: Any, n_rows: int) -> np.ndarray:
    if isinstance(y, (list, tuple)):
        y = y[0]

    y = np.asarray(y)

    if y.ndim == 2 and y.shape == (n_rows, 32):
        probs = y
    elif y.ndim == 3 and y.shape[0] == n_rows and y.shape[-1] == 32:
        probs = y[:, y.shape[1] // 2 if y.shape[1] > 1 else 0, :]
    else:
        raise ValueError(f"Unexpected prediction shape: {y.shape}")

    return np.clip(probs.astype(np.float32), 0.0, 1.0)


def predict_center_probs(model, window_bits: np.ndarray) -> np.ndarray:
    x = window_bits.astype(np.float32)[None, ...]
    y = model.predict(x, verbose=0)
    probs = _extract_probs_from_predict_output(y, n_rows=1)
    return probs[0]


def predict_batch_center_probs(model, windows: np.ndarray, batch_predict_size: int) -> np.ndarray:
    y = model.predict(windows.astype(np.float32), verbose=0, batch_size=batch_predict_size)
    return _extract_probs_from_predict_output(y, n_rows=int(windows.shape[0]))


def load_eval_trajectories(
    *,
    model_ref: ModelRef,
    ber: int,
    limit: int,
    smoke: bool = False,
) -> List[TrajectorySample]:
    cfg = load_effective_config(model_ref.effective_config)
    noise_dir, clean_dir = _get_noise_clean_dirs_from_config(cfg)

    eval_csv = model_ref.model_dir / "eval_per_file.csv"
    if not eval_csv.exists():
        raise FileNotFoundError(f"Missing eval_per_file.csv: {eval_csv}")

    rows = _read_eval_csv_rows(eval_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {eval_csv}")

    ber_rows = [row for row in rows if _extract_row_ber(row) == int(ber)]
    if not ber_rows:
        raise RuntimeError(f"No rows for BER={ber} found in {eval_csv}")

    selected = ber_rows[:1] if smoke else ber_rows[:limit]

    samples: List[TrajectorySample] = []
    seen_ids = set()

    for row in selected:
        noisy_hint = _first_present(row, ["file", "noisy_file", "noisy_path", "noisy", "noisy_fpath", "path"])
        clean_hint = _first_present(row, ["clean_file", "clean_path", "clean", "target_file", "target_path"])

        noisy_path = _resolve_existing_path(
            noisy_hint,
            noise_dir=noise_dir,
            clean_dir=clean_dir,
            base_dir=str(model_ref.model_dir),
        )
        if not noisy_path:
            continue

        clean_path = (
            _resolve_existing_path(
                clean_hint,
                noise_dir=noise_dir,
                clean_dir=clean_dir,
                base_dir=str(model_ref.model_dir),
            )
            if clean_hint else ""
        )
        if not clean_path:
            clean_path = _find_matching_clean(noisy_path, clean_dir)
        if not clean_path:
            continue

        noisy_bits = _load_bits_any(noisy_path)
        clean_bits = _load_bits_any(clean_path)

        if noisy_bits is None or clean_bits is None:
            continue

        T = min(int(noisy_bits.shape[0]), int(clean_bits.shape[0]))
        noisy_bits = noisy_bits[:T, :]
        clean_bits = clean_bits[:T, :]

        traj_id = _first_present(row, ["traj_id", "trajectory_id", "file", "noisy_file", "path"])
        if not traj_id:
            traj_id = os.path.basename(noisy_path)

        if traj_id in seen_ids:
            continue
        seen_ids.add(traj_id)

        samples.append(
            TrajectorySample(
                traj_id=str(traj_id),
                ber=int(ber),
                noisy_bits=noisy_bits.astype(np.uint8),
                clean_bits=clean_bits.astype(np.uint8),
            )
        )

    if not samples:
        raise RuntimeError(f"Could not load any trajectory samples for BER={ber} from {eval_csv}")

    return samples


# ============================================================
# Inference helpers
# ============================================================

def probs_to_hard_bits(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (np.asarray(probs) >= threshold).astype(np.uint8)


def flip_probs_from_clean_probs(clean_probs: np.ndarray, noisy_bits_row: np.ndarray) -> np.ndarray:
    clean_probs = np.asarray(clean_probs, dtype=np.float32).reshape(32)
    noisy_bits_row = np.asarray(noisy_bits_row, dtype=np.float32).reshape(32)
    return np.abs(clean_probs - noisy_bits_row).astype(np.float32)


def initial_single_pass_predictions(
    model,
    noisy_bits: np.ndarray,
    win_len: int,
    batch_predict_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Batched first pass over the whole trajectory.
    Returns:
      pred_probs: (T,32)
      pred_bits:  (T,32)
      heat:       (T,)
    """
    windows = build_all_windows(noisy_bits, win_len=win_len)
    pred_probs = predict_batch_center_probs(model, windows, batch_predict_size=batch_predict_size)
    pred_bits = probs_to_hard_bits(pred_probs)
    heat = np.mean(np.abs(pred_probs - noisy_bits.astype(np.float32)), axis=1).astype(np.float32)
    return pred_probs, pred_bits, heat


def recurrent_denoise(
    model,
    noisy_bits: np.ndarray,
    order: np.ndarray,
    win_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    T = noisy_bits.shape[0]
    work = noisy_bits.copy().astype(np.uint8)
    per_step_heat = np.zeros((T,), dtype=np.float32)

    for step_idx, t in enumerate(order):
        window = sliding_window_center(work, center=int(t), win_len=win_len)
        probs = predict_center_probs(model, window)
        flip_probs = flip_probs_from_clean_probs(probs, work[int(t)])
        per_step_heat[step_idx] = float(np.mean(flip_probs))
        work[int(t)] = probs_to_hard_bits(probs)

    return work, per_step_heat


def build_orders(initial_heat: np.ndarray) -> Dict[str, np.ndarray]:
    T = len(initial_heat)
    seq = np.arange(T, dtype=np.int32)
    hot_to_cold = np.argsort(-initial_heat).astype(np.int32)
    cold_to_hot = np.argsort(initial_heat).astype(np.int32)
    return {
        "recurrent_sequential": seq,
        "recurrent_hot_to_cold": hot_to_cold,
        "recurrent_cold_to_hot": cold_to_hot,
    }


# ============================================================
# Residual helpers
# ============================================================

def summarize_residuals(
    pred_vals: np.ndarray,
    clean_vals: np.ndarray,
) -> Tuple[ResidualRecord, np.ndarray]:
    pred_vals = np.asarray(pred_vals, dtype=np.float64)
    clean_vals = np.asarray(clean_vals, dtype=np.float64)

    residuals = pred_vals - clean_vals
    mask = np.isfinite(residuals)

    finite_resid = residuals[mask]
    n_total = int(len(residuals))
    n_finite = int(np.sum(mask))
    n_invalid = int(n_total - n_finite)

    if n_finite == 0:
        dummy = ResidualRecord(
            model_name="",
            rep=-1,
            seed=-1,
            ber=-1,
            traj_id="",
            method="",
            n_total=n_total,
            n_finite=n_finite,
            n_invalid=n_invalid,
            residual_mean=float("nan"),
            residual_std=float("nan"),
            residual_mae=float("nan"),
            residual_median_abs=float("nan"),
            residual_min=float("nan"),
            residual_max=float("nan"),
            residual_p05=float("nan"),
            residual_p95=float("nan"),
        )
        return dummy, residuals

    abs_res = np.abs(finite_resid)
    dummy = ResidualRecord(
        model_name="",
        rep=-1,
        seed=-1,
        ber=-1,
        traj_id="",
        method="",
        n_total=n_total,
        n_finite=n_finite,
        n_invalid=n_invalid,
        residual_mean=float(np.mean(finite_resid)),
        residual_std=float(np.std(finite_resid, ddof=1)) if n_finite > 1 else 0.0,
        residual_mae=float(np.mean(abs_res)),
        residual_median_abs=float(np.median(abs_res)),
        residual_min=float(np.min(finite_resid)),
        residual_max=float(np.max(finite_resid)),
        residual_p05=float(np.percentile(finite_resid, 5)),
        residual_p95=float(np.percentile(finite_resid, 95)),
    )
    return dummy, residuals


# ============================================================
# Plot helpers
# ============================================================

def save_bitmap(bits: np.ndarray, title: str, out_path: Path) -> None:
    safe_mkdir(out_path.parent)
    plt.figure(figsize=(12, 4))
    plt.imshow(bits.T, aspect="auto", interpolation="nearest")
    plt.xlabel("Observation index")
    plt.ylabel("Bit index")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_heatmap_line(heat: np.ndarray, title: str, out_path: Path) -> None:
    safe_mkdir(out_path.parent)
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(len(heat)), heat)
    plt.xlabel("Observation index")
    plt.ylabel("Avg P(bit flip)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_visit_order(order: np.ndarray, title: str, out_path: Path) -> None:
    safe_mkdir(out_path.parent)
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(len(order)), order)
    plt.xlabel("Visit step")
    plt.ylabel("Trajectory index visited")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_residual_trace(residuals: np.ndarray, title: str, out_path: Path) -> None:
    safe_mkdir(out_path.parent)
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(len(residuals)), residuals)
    plt.xlabel("Observation index")
    plt.ylabel("Residual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_abs_residual_trace(residuals: np.ndarray, title: str, out_path: Path) -> None:
    safe_mkdir(out_path.parent)
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(len(residuals)), np.abs(residuals))
    plt.xlabel("Observation index")
    plt.ylabel("|Residual|")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_residual_hist_overlay(residuals_by_method: Dict[str, np.ndarray], title: str, out_path: Path) -> None:
    safe_mkdir(out_path.parent)
    plt.figure(figsize=(10, 4))
    for method, residuals in residuals_by_method.items():
        finite = np.asarray(residuals, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            continue
        plt.hist(finite, bins=60, alpha=0.40, density=True, label=method)
    plt.xlabel("Residual")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


# ============================================================
# CSV writers / readers
# ============================================================

def write_eval_records_csv(path: Path, rows: List[EvalRecord]) -> None:
    safe_mkdir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model_name", "rep", "seed", "ber", "traj_id", "method",
                "rmse", "rmse_trim5_proxy", "value_min", "value_max",
                "n_total", "n_finite", "n_invalid",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "model_name": r.model_name,
                    "rep": r.rep,
                    "seed": r.seed,
                    "ber": r.ber,
                    "traj_id": r.traj_id,
                    "method": r.method,
                    "rmse": fmt_float(r.rmse),
                    "rmse_trim5_proxy": fmt_float(r.rmse_trim5_proxy),
                    "value_min": fmt_float(r.value_min),
                    "value_max": fmt_float(r.value_max),
                    "n_total": r.n_total,
                    "n_finite": r.n_finite,
                    "n_invalid": r.n_invalid,
                }
            )


def write_residual_records_csv(path: Path, rows: List[ResidualRecord]) -> None:
    safe_mkdir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model_name", "rep", "seed", "ber", "traj_id", "method",
                "n_total", "n_finite", "n_invalid",
                "residual_mean", "residual_std", "residual_mae", "residual_median_abs",
                "residual_min", "residual_max", "residual_p05", "residual_p95",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "model_name": r.model_name,
                    "rep": r.rep,
                    "seed": r.seed,
                    "ber": r.ber,
                    "traj_id": r.traj_id,
                    "method": r.method,
                    "n_total": r.n_total,
                    "n_finite": r.n_finite,
                    "n_invalid": r.n_invalid,
                    "residual_mean": fmt_float(r.residual_mean),
                    "residual_std": fmt_float(r.residual_std),
                    "residual_mae": fmt_float(r.residual_mae),
                    "residual_median_abs": fmt_float(r.residual_median_abs),
                    "residual_min": fmt_float(r.residual_min),
                    "residual_max": fmt_float(r.residual_max),
                    "residual_p05": fmt_float(r.residual_p05),
                    "residual_p95": fmt_float(r.residual_p95),
                }
            )


def write_delta_records_csv(path: Path, rows: List[DeltaRecord]) -> None:
    safe_mkdir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model_name", "rep", "seed", "ber", "traj_id", "method",
                "delta_rmse_vs_single_pass", "delta_residual_mae_vs_single_pass",
                "improved_vs_single_pass",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "model_name": r.model_name,
                    "rep": r.rep,
                    "seed": r.seed,
                    "ber": r.ber,
                    "traj_id": r.traj_id,
                    "method": r.method,
                    "delta_rmse_vs_single_pass": fmt_float(r.delta_rmse_vs_single_pass),
                    "delta_residual_mae_vs_single_pass": fmt_float(r.delta_residual_mae_vs_single_pass),
                    "improved_vs_single_pass": r.improved_vs_single_pass,
                }
            )


def _read_csv_as_dicts(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def aggregate_eval_rows(rows: List[EvalRecord], group_keys: List[str]) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[Any, ...], List[EvalRecord]] = {}
    for r in rows:
        key = tuple(getattr(r, k) for k in group_keys)
        buckets.setdefault(key, []).append(r)

    out_rows: List[Dict[str, Any]] = []
    for key, rs in sorted(buckets.items()):
        rmses = [r.rmse for r in rs]
        row = {k: v for k, v in zip(group_keys, key)}
        row["n"] = len(rs)
        row["mean_rmse"] = mean(rmses)
        row["mean_rmse_trim5"] = quantile_trimmed_mean(rmses, 0.05)
        row["std_rmse"] = std(rmses)
        row["min_rmse"] = min(rmses) if rmses else None
        row["max_rmse"] = max(rmses) if rmses else None
        row["mean_invalid"] = mean([r.n_invalid for r in rs])
        out_rows.append(row)
    return out_rows


def aggregate_residual_rows(rows: List[ResidualRecord], group_keys: List[str]) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[Any, ...], List[ResidualRecord]] = {}
    for r in rows:
        key = tuple(getattr(r, k) for k in group_keys)
        buckets.setdefault(key, []).append(r)

    out_rows: List[Dict[str, Any]] = []
    for key, rs in sorted(buckets.items()):
        row = {k: v for k, v in zip(group_keys, key)}
        row["n"] = len(rs)
        row["mean_residual_mean"] = mean([r.residual_mean for r in rs])
        row["mean_residual_std"] = mean([r.residual_std for r in rs])
        row["mean_residual_mae"] = mean([r.residual_mae for r in rs])
        row["mean_residual_median_abs"] = mean([r.residual_median_abs for r in rs])
        row["mean_residual_p05"] = mean([r.residual_p05 for r in rs])
        row["mean_residual_p95"] = mean([r.residual_p95 for r in rs])
        row["mean_invalid"] = mean([r.n_invalid for r in rs])
        out_rows.append(row)
    return out_rows


def aggregate_delta_rows(rows: List[DeltaRecord], group_keys: List[str]) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[Any, ...], List[DeltaRecord]] = {}
    for r in rows:
        key = tuple(getattr(r, k) for k in group_keys)
        buckets.setdefault(key, []).append(r)

    out_rows: List[Dict[str, Any]] = []
    for key, rs in sorted(buckets.items()):
        row = {k: v for k, v in zip(group_keys, key)}
        row["n"] = len(rs)
        row["mean_delta_rmse_vs_single_pass"] = mean([r.delta_rmse_vs_single_pass for r in rs])
        row["mean_delta_residual_mae_vs_single_pass"] = mean([r.delta_residual_mae_vs_single_pass for r in rs])
        row["win_rate_vs_single_pass"] = mean([r.improved_vs_single_pass for r in rs])
        out_rows.append(row)
    return out_rows


def write_dict_rows_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    safe_mkdir(path.parent)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            cooked = {}
            for k, v in row.items():
                if isinstance(v, float):
                    cooked[k] = fmt_float(v)
                else:
                    cooked[k] = v
            w.writerow(cooked)


# ============================================================
# Main experiment logic
# ============================================================

def evaluate_one_model(
    model_ref: ModelRef,
    out_root: Path,
    bers: List[int],
    eval_n_per_ber: int,
    smoke: bool,
    save_examples: bool,
    win_len: int,
    batch_predict_size: int,
) -> Tuple[List[EvalRecord], List[ResidualRecord], List[DeltaRecord]]:

    model_cfg = load_effective_config(model_ref.effective_config)
    model = build_model_from_effective_config(model_cfg)
    model.load_weights(str(model_ref.ckpt_path))

    inferred_win_len = infer_window_len_from_config(model_cfg, model)
    if int(win_len) != int(inferred_win_len):
        print(f"[EXP4][INFO] Overriding win_len {win_len} -> {inferred_win_len} from model/config")
    win_len = int(inferred_win_len)

    eval_rows: List[EvalRecord] = []
    residual_rows: List[ResidualRecord] = []
    delta_rows: List[DeltaRecord] = []
    model_name = f"rep{model_ref.rep}_s{model_ref.seed}"

    for ber in bers:
        limit = 1 if smoke else eval_n_per_ber
        trajs = load_eval_trajectories(
            model_ref=model_ref,
            ber=ber,
            limit=limit,
            smoke=smoke,
        )

        model_ber_dir = out_root / f"model_{model_name}" / f"ber_{ber}"
        examples_dir = model_ber_dir / "examples"
        metrics_dir = model_ber_dir / "metrics"
        safe_mkdir(examples_dir)
        safe_mkdir(metrics_dir)

        example_saved = False

        for sample in trajs:
            noisy_bits = sample.noisy_bits.astype(np.uint8)
            clean_bits = sample.clean_bits.astype(np.uint8)
            clean_vals = bits_matrix_to_float_series(clean_bits).astype(np.float64)

            pred_probs_sp, pred_bits_sp, initial_heat = initial_single_pass_predictions(
                model=model,
                noisy_bits=noisy_bits,
                win_len=win_len,
                batch_predict_size=batch_predict_size,
            )

            pred_bits_by_method: Dict[str, np.ndarray] = {"single_pass": pred_bits_sp}
            residuals_by_method: Dict[str, np.ndarray] = {}

            orders = build_orders(initial_heat)
            for method_name, order in orders.items():
                pred_bits_rec, _per_step_heat = recurrent_denoise(
                    model=model,
                    noisy_bits=noisy_bits,
                    order=order,
                    win_len=win_len,
                )
                pred_bits_by_method[method_name] = pred_bits_rec

            per_traj_eval: Dict[str, EvalRecord] = {}
            per_traj_resid: Dict[str, ResidualRecord] = {}

            for method_name in METHODS:
                pred_bits = pred_bits_by_method[method_name]
                pred_vals = bits_matrix_to_float_series(pred_bits).astype(np.float64)

                rmse_val, n_total, n_finite, n_invalid = rmse_from_values(pred_vals, clean_vals)
                finite_pred = pred_vals[np.isfinite(pred_vals)]

                eval_rec = EvalRecord(
                    model_name=model_name,
                    rep=model_ref.rep,
                    seed=model_ref.seed,
                    ber=ber,
                    traj_id=sample.traj_id,
                    method=method_name,
                    rmse=rmse_val,
                    rmse_trim5_proxy=rmse_val,
                    value_min=float(np.min(finite_pred)) if finite_pred.size > 0 else float("nan"),
                    value_max=float(np.max(finite_pred)) if finite_pred.size > 0 else float("nan"),
                    n_total=n_total,
                    n_finite=n_finite,
                    n_invalid=n_invalid,
                )
                eval_rows.append(eval_rec)
                per_traj_eval[method_name] = eval_rec

                resid_summary, residual_trace = summarize_residuals(pred_vals, clean_vals)
                resid_summary.model_name = model_name
                resid_summary.rep = model_ref.rep
                resid_summary.seed = model_ref.seed
                resid_summary.ber = ber
                resid_summary.traj_id = sample.traj_id
                resid_summary.method = method_name
                residual_rows.append(resid_summary)
                per_traj_resid[method_name] = resid_summary
                residuals_by_method[method_name] = residual_trace

            base_eval = per_traj_eval["single_pass"]
            base_resid = per_traj_resid["single_pass"]

            for method_name in METHODS:
                if method_name == "single_pass":
                    continue
                cur_eval = per_traj_eval[method_name]
                cur_resid = per_traj_resid[method_name]
                delta_rows.append(
                    DeltaRecord(
                        model_name=model_name,
                        rep=model_ref.rep,
                        seed=model_ref.seed,
                        ber=ber,
                        traj_id=sample.traj_id,
                        method=method_name,
                        delta_rmse_vs_single_pass=float(cur_eval.rmse - base_eval.rmse),
                        delta_residual_mae_vs_single_pass=float(cur_resid.residual_mae - base_resid.residual_mae),
                        improved_vs_single_pass=int(cur_eval.rmse < base_eval.rmse),
                    )
                )

            if save_examples and not example_saved:
                save_bitmap(noisy_bits, f"Noisy Input Bits | {model_name} | BER {ber}", examples_dir / "input_bits.png")
                save_bitmap(clean_bits, f"Clean Target Bits | {model_name} | BER {ber}", examples_dir / "target_bits.png")

                for method_name in METHODS:
                    save_bitmap(
                        pred_bits_by_method[method_name],
                        f"Prediction Bits | {method_name} | {model_name} | BER {ber}",
                        examples_dir / f"pred_{method_name}_bits.png",
                    )

                save_heatmap_line(
                    initial_heat,
                    f"Initial Avg Flip-Prob Heat | {model_name} | BER {ber}",
                    examples_dir / "initial_heatmap.png",
                )
                save_visit_order(
                    orders["recurrent_hot_to_cold"],
                    f"Visit Order | hot_to_cold | {model_name} | BER {ber}",
                    examples_dir / "visit_order_hot_to_cold.png",
                )
                save_visit_order(
                    orders["recurrent_cold_to_hot"],
                    f"Visit Order | cold_to_hot | {model_name} | BER {ber}",
                    examples_dir / "visit_order_cold_to_hot.png",
                )

                for method_name in METHODS:
                    save_residual_trace(
                        residuals_by_method[method_name],
                        f"Residual Trace | {method_name} | {model_name} | BER {ber}",
                        examples_dir / f"residual_trace_{method_name}.png",
                    )
                    save_abs_residual_trace(
                        residuals_by_method[method_name],
                        f"|Residual| Trace | {method_name} | {model_name} | BER {ber}",
                        examples_dir / f"abs_residual_trace_{method_name}.png",
                    )

                save_residual_hist_overlay(
                    residuals_by_method,
                    f"Residual Histogram Overlay | {model_name} | BER {ber}",
                    examples_dir / "residual_hist_overlay.png",
                )

                example_saved = True

        per_file_csv = metrics_dir / "per_file_metrics.csv"
        per_resid_csv = metrics_dir / "per_traj_residuals.csv"

        rows_subset = [r for r in eval_rows if r.model_name == model_name and r.ber == ber]
        resid_subset = [r for r in residual_rows if r.model_name == model_name and r.ber == ber]

        write_eval_records_csv(per_file_csv, rows_subset)
        write_residual_records_csv(per_resid_csv, resid_subset)

    return eval_rows, residual_rows, delta_rows


# ============================================================
# Worker / merge helpers
# ============================================================

def shard_indices_round_robin(n_items: int, n_shards: int) -> List[List[int]]:
    shards = [[] for _ in range(n_shards)]
    for i in range(n_items):
        shards[i % n_shards].append(i)
    return shards


def run_selected_models(
    *,
    model_refs: List[ModelRef],
    selected_indices: List[int],
    out_root: Path,
    bers: List[int],
    eval_n_per_ber: int,
    smoke: bool,
    save_examples: bool,
    win_len: int,
    batch_predict_size: int,
) -> Tuple[List[EvalRecord], List[ResidualRecord], List[DeltaRecord]]:

    all_eval_rows: List[EvalRecord] = []
    all_residual_rows: List[ResidualRecord] = []
    all_delta_rows: List[DeltaRecord] = []

    for local_pos, idx in enumerate(selected_indices, start=1):
        mr = model_refs[idx]
        print(f"[EXP4] --------------------------------------------------")
        print(f"[EXP4] model {local_pos}/{len(selected_indices)}  global_idx={idx}  rep={mr.rep} seed={mr.seed}")
        print(f"[EXP4] --------------------------------------------------")

        eval_rows, residual_rows, delta_rows = evaluate_one_model(
            model_ref=mr,
            out_root=out_root,
            bers=bers,
            eval_n_per_ber=eval_n_per_ber,
            smoke=smoke,
            save_examples=save_examples,
            win_len=win_len,
            batch_predict_size=batch_predict_size,
        )
        all_eval_rows.extend(eval_rows)
        all_residual_rows.extend(residual_rows)
        all_delta_rows.extend(delta_rows)

    return all_eval_rows, all_residual_rows, all_delta_rows


def write_worker_outputs(
    *,
    out_root: Path,
    eval_rows: List[EvalRecord],
    residual_rows: List[ResidualRecord],
    delta_rows: List[DeltaRecord],
) -> None:
    write_eval_records_csv(out_root / "exp4_runs.csv", eval_rows)
    write_dict_rows_csv(out_root / "exp4_per_ber.csv", aggregate_eval_rows(eval_rows, ["ber", "method"]))
    write_dict_rows_csv(out_root / "exp4_by_method.csv", aggregate_eval_rows(eval_rows, ["method"]))
    write_dict_rows_csv(out_root / "exp4_by_model.csv", aggregate_eval_rows(eval_rows, ["model_name", "method"]))
    write_dict_rows_csv(out_root / "exp4_by_method_ber.csv", aggregate_eval_rows(eval_rows, ["model_name", "ber", "method"]))

    write_residual_records_csv(out_root / "exp4_residuals_per_traj.csv", residual_rows)
    write_dict_rows_csv(out_root / "exp4_residuals_by_method.csv", aggregate_residual_rows(residual_rows, ["method"]))
    write_dict_rows_csv(out_root / "exp4_residuals_by_ber_method.csv", aggregate_residual_rows(residual_rows, ["ber", "method"]))
    write_dict_rows_csv(
        out_root / "exp4_residuals_by_model_ber_method.csv",
        aggregate_residual_rows(residual_rows, ["model_name", "ber", "method"]),
    )

    write_delta_records_csv(out_root / "exp4_deltas_vs_single_pass.csv", delta_rows)
    write_dict_rows_csv(
        out_root / "exp4_deltas_by_ber_method.csv",
        aggregate_delta_rows(delta_rows, ["ber", "method"]),
    )
    write_dict_rows_csv(
        out_root / "exp4_deltas_by_model_ber_method.csv",
        aggregate_delta_rows(delta_rows, ["model_name", "ber", "method"]),
    )


def parse_eval_records_dicts(rows: List[Dict[str, str]]) -> List[EvalRecord]:
    out: List[EvalRecord] = []
    for r in rows:
        out.append(
            EvalRecord(
                model_name=r["model_name"],
                rep=int(r["rep"]),
                seed=int(r["seed"]),
                ber=int(r["ber"]),
                traj_id=r["traj_id"],
                method=r["method"],
                rmse=float(r["rmse"]) if r["rmse"] else float("nan"),
                rmse_trim5_proxy=float(r["rmse_trim5_proxy"]) if r["rmse_trim5_proxy"] else float("nan"),
                value_min=float(r["value_min"]) if r["value_min"] else float("nan"),
                value_max=float(r["value_max"]) if r["value_max"] else float("nan"),
                n_total=int(r["n_total"]),
                n_finite=int(r["n_finite"]),
                n_invalid=int(r["n_invalid"]),
            )
        )
    return out


def parse_residual_records_dicts(rows: List[Dict[str, str]]) -> List[ResidualRecord]:
    out: List[ResidualRecord] = []
    for r in rows:
        out.append(
            ResidualRecord(
                model_name=r["model_name"],
                rep=int(r["rep"]),
                seed=int(r["seed"]),
                ber=int(r["ber"]),
                traj_id=r["traj_id"],
                method=r["method"],
                n_total=int(r["n_total"]),
                n_finite=int(r["n_finite"]),
                n_invalid=int(r["n_invalid"]),
                residual_mean=float(r["residual_mean"]) if r["residual_mean"] else float("nan"),
                residual_std=float(r["residual_std"]) if r["residual_std"] else float("nan"),
                residual_mae=float(r["residual_mae"]) if r["residual_mae"] else float("nan"),
                residual_median_abs=float(r["residual_median_abs"]) if r["residual_median_abs"] else float("nan"),
                residual_min=float(r["residual_min"]) if r["residual_min"] else float("nan"),
                residual_max=float(r["residual_max"]) if r["residual_max"] else float("nan"),
                residual_p05=float(r["residual_p05"]) if r["residual_p05"] else float("nan"),
                residual_p95=float(r["residual_p95"]) if r["residual_p95"] else float("nan"),
            )
        )
    return out


def parse_delta_records_dicts(rows: List[Dict[str, str]]) -> List[DeltaRecord]:
    out: List[DeltaRecord] = []
    for r in rows:
        out.append(
            DeltaRecord(
                model_name=r["model_name"],
                rep=int(r["rep"]),
                seed=int(r["seed"]),
                ber=int(r["ber"]),
                traj_id=r["traj_id"],
                method=r["method"],
                delta_rmse_vs_single_pass=float(r["delta_rmse_vs_single_pass"]) if r["delta_rmse_vs_single_pass"] else float("nan"),
                delta_residual_mae_vs_single_pass=float(r["delta_residual_mae_vs_single_pass"]) if r["delta_residual_mae_vs_single_pass"] else float("nan"),
                improved_vs_single_pass=int(r["improved_vs_single_pass"]),
            )
        )
    return out


def merge_worker_outputs(parent_out_root: Path, worker_dirs: List[Path]) -> None:
    all_eval_rows: List[EvalRecord] = []
    all_residual_rows: List[ResidualRecord] = []
    all_delta_rows: List[DeltaRecord] = []

    for wd in worker_dirs:
        all_eval_rows.extend(parse_eval_records_dicts(_read_csv_as_dicts(wd / "exp4_runs.csv")))
        all_residual_rows.extend(parse_residual_records_dicts(_read_csv_as_dicts(wd / "exp4_residuals_per_traj.csv")))
        all_delta_rows.extend(parse_delta_records_dicts(_read_csv_as_dicts(wd / "exp4_deltas_vs_single_pass.csv")))

    write_worker_outputs(
        out_root=parent_out_root,
        eval_rows=all_eval_rows,
        residual_rows=all_residual_rows,
        delta_rows=all_delta_rows,
    )


def run_worker_subprocesses(
    *,
    args,
    model_refs: List[ModelRef],
) -> int:
    gpu_list = [g.strip() for g in str(args.gpus).split(",") if g.strip()]
    if len(gpu_list) <= 1:
        raise RuntimeError("run_worker_subprocesses called without multiple GPUs")

    shards = shard_indices_round_robin(len(model_refs), len(gpu_list))
    worker_dirs: List[Path] = []
    procs: List[Tuple[subprocess.Popen, str, List[int], Path]] = []

    for gpu_id, indices in zip(gpu_list, shards):
        if not indices:
            continue

        worker_out = Path(args.out_root_rel) / f"worker_gpu{gpu_id}"
        safe_mkdir(worker_out)
        worker_dirs.append(worker_out)

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--exp3_root", str(args.exp3_root),
            "--out_root_rel", str(worker_out),
            "--bers", *[str(b) for b in args.bers],
            "--max_models", str(args.max_models),
            "--eval_n_per_ber", str(args.eval_n_per_ber),
            "--win_len", str(args.win_len),
            "--batch_predict_size", str(args.batch_predict_size),
            "--worker_mode",
            "--local_gpu", str(gpu_id),
            "--model_indices", *[str(i) for i in indices],
        ]
        if args.smoke:
            cmd.append("--smoke")
        if args.save_examples:
            cmd.append("--save_examples")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        print(f"[EXP4] Launching worker on GPU {gpu_id} for model indices {indices}")
        proc = subprocess.Popen(cmd, env=env)
        procs.append((proc, gpu_id, indices, worker_out))

    rc = 0
    for proc, gpu_id, indices, worker_out in procs:
        p_rc = proc.wait()
        print(f"[EXP4] Worker GPU {gpu_id} indices {indices} exited rc={p_rc}")
        if p_rc != 0:
            rc = p_rc if rc == 0 else rc

    if rc != 0:
        return rc

    merge_worker_outputs(Path(args.out_root_rel), worker_dirs)
    return 0


# ============================================================
# Main
# ============================================================

def main() -> int:
    ap = argparse.ArgumentParser()

    ap.add_argument("--exp3_root", type=str, required=True, help="Path like results/exp3/z_size_sweep_full")
    ap.add_argument("--out_root_rel", type=str, required=True, help="Output folder for exp4 results")
    ap.add_argument("--bers", type=int, nargs="+", default=DEFAULT_BERS)
    ap.add_argument("--max_models", type=int, default=5)
    ap.add_argument("--eval_n_per_ber", type=int, default=100)
    ap.add_argument("--win_len", type=int, default=WIN_LEN_DEFAULT)
    ap.add_argument("--batch_predict_size", type=int, default=128, help="Batch size for initial single-pass inference")
    ap.add_argument("--smoke", action="store_true", help="1 trajectory per model per BER")
    ap.add_argument("--save_examples", action="store_true", help="Save one example artifact set per model per BER")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--gpus", type=str, default=None, help="Comma-separated GPUs for parent task-parallel execution, e.g. '0,1'")

    # internal worker-only
    ap.add_argument("--worker_mode", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--local_gpu", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--model_indices", type=int, nargs="*", default=None, help=argparse.SUPPRESS)

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    exp3_root = Path(args.exp3_root)
    out_root = Path(args.out_root_rel)
    safe_mkdir(out_root)

    model_refs = discover_exp3_mlp256_models(exp3_root, max_models=args.max_models)
    if not model_refs:
        print(f"[EXP4] ERROR: no models discovered under {exp3_root}")
        return 2

    write_discovered_models_csv(out_root / "discovered_models.csv", model_refs)

    print(f"[EXP4] discovered {len(model_refs)} model(s)")
    for idx, mr in enumerate(model_refs):
        print(f"[EXP4] idx={idx} rep={mr.rep} seed={mr.seed} ckpt={mr.ckpt_path}")

    # Parent multi-GPU orchestration
    if (not args.worker_mode) and args.gpus:
        gpu_list = [g.strip() for g in str(args.gpus).split(",") if g.strip()]
        if len(gpu_list) > 1:
            return run_worker_subprocesses(args=args, model_refs=model_refs)

    # Worker / single-process path
    if args.local_gpu is not None:
        print(f"[EXP4] worker pinned to CUDA_VISIBLE_DEVICES={args.local_gpu}")

    selected_indices = list(range(len(model_refs)))
    if args.worker_mode and args.model_indices:
        selected_indices = [i for i in args.model_indices if 0 <= int(i) < len(model_refs)]

    all_eval_rows, all_residual_rows, all_delta_rows = run_selected_models(
        model_refs=model_refs,
        selected_indices=selected_indices,
        out_root=out_root,
        bers=list(args.bers),
        eval_n_per_ber=int(args.eval_n_per_ber),
        smoke=bool(args.smoke),
        save_examples=bool(args.save_examples),
        win_len=int(args.win_len),
        batch_predict_size=int(args.batch_predict_size),
    )

    write_worker_outputs(
        out_root=out_root,
        eval_rows=all_eval_rows,
        residual_rows=all_residual_rows,
        delta_rows=all_delta_rows,
    )

    print(f"[EXP4] wrote: {out_root / 'discovered_models.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_runs.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_per_ber.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_by_method.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_by_model.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_by_method_ber.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_residuals_per_traj.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_residuals_by_method.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_residuals_by_ber_method.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_residuals_by_model_ber_method.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_deltas_vs_single_pass.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_deltas_by_ber_method.csv'}")
    print(f"[EXP4] wrote: {out_root / 'exp4_deltas_by_model_ber_method.csv'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())