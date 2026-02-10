#!/usr/bin/env python3
"""
experiments/exp1_run_xca_encoders.py
----------------------------------------------------------------------
Exp1: Cross-Attention encoder ablation sweep (Exp0-style orchestrator)

Encoders:
  1) xca_past_mlp
  2) xca_bidir_mlp
  3) xca_bidir_fuseattn_mlp

DROP-IN (updated 2026-02-07)
----------------------------------------------------------------------

What this drop-in guarantees (NEW / REQUIRED):
1) ALWAYS uses STANDARD TRAINER (like exp0.py / exp_test_run.py)
   - No round-robin, no hard-mining, regardless of CLI flags.
   - Writes:
       training.trainer="standard"
       training.trainer_type="standard"
       training.train_loop="standard"
       training.mode="standard"
     and disables RR/HM blocks.

2) Forces RMSE loss + RMSE eval (as before)
   - loss.recon_type="rmse" (and related aliases)
   - evaluation: stratified per BER, eval_mode="rmse"

3) Produces example bit plots after eval (NEW / REQUIRED)
   - After each successful run (rc==0), loads best.weights.h5
     from <run_dir>/ckpt/ and generates:
       <run_dir>/bitplots/bitview_BER{ber}.png
     using one shared NPZ per BER (stable selection) so plots are comparable
     across variants and repeats.

Outputs:
  <out_root>/exp1_run_manifest.csv
  <out_root>/exp1_summary_per_ber_runs.csv
  <out_root>/exp1_summary_per_ber.csv (if pandas)
  <out_root>/exp1_summary_overall.csv (if pandas)

Notes:
- This wrapper still calls experiments/exp_runner.py via subprocess per run.
- CLI flags for RR/HM are accepted for backward compatibility but ignored.
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import csv
import argparse
import subprocess
import random
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Repo path MUST be set before importing repo modules
# ----------------------------------------------------------------------
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required for exp1_run_xca_encoders.py") from e

try:
    import pandas as pd
except Exception:
    pd = None

from experiments.exp1_run import load_yaml, deep_update, ensure_dirs

CFG_DIR_DEFAULT = os.path.join(EXP_DIR, "configs")

DEFAULT_CONFIGS = [
    "exp1_xca_past_mlp.yaml",
    "exp1_xca_bidir_mlp.yaml",
    "exp1_xca_bidir_fuseattn_mlp.yaml",
]

# Updated repo policy paths (matches exp0.py)
FORCED_CLEAN_DIR_REL = os.path.join("data", "Clean")
FORCED_NOISE_DIR_REL = os.path.join("data", "Train_Validation")


# =============================================================================
# Small utilities
# =============================================================================

def _clear_screen() -> None:
    try:
        if sys.stdout.isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
    except Exception:
        pass


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _to_float(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.strip() == "":
            return default
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _to_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.strip() == "":
            return default
        return int(float(x))
    except Exception:
        return default


def _tail_file(path: str, n_lines: int = 50, max_bytes: int = 256_000) -> List[str]:
    if not os.path.isfile(path):
        return []
    n_lines = max(1, int(n_lines))
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            read_size = min(size, int(max_bytes))
            f.seek(-read_size, os.SEEK_END)
            data = f.read().decode("utf-8", errors="replace")
        lines = data.splitlines(True)
        return lines[-n_lines:]
    except Exception:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            return lines[-n_lines:]
        except Exception:
            return []


def _last_nonempty_line(path: str) -> str:
    lines = _tail_file(path, n_lines=30)
    for ln in reversed(lines):
        s = ln.strip()
        if s:
            return s
    return ""


def _forced_dirs_abs_or_fallback(cfg: dict) -> Tuple[str, str]:
    forced_clean = os.path.abspath(os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL))
    forced_noise = os.path.abspath(os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL))
    if os.path.isdir(forced_clean) and os.path.isdir(forced_noise):
        return forced_clean, forced_noise
    # fallback to whatever config says
    clean_dir = cfg.get("clean_dir") or (cfg.get("data", {}) or {}).get("clean_dir") or forced_clean
    noise_dir = (
        cfg.get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("noise_dir")
        or forced_noise
    )
    return os.path.abspath(clean_dir), os.path.abspath(noise_dir)


def _make_balanced_ber_sequence(bers: List[int], epochs: int, seed: int) -> List[int]:
    bers = [int(b) for b in bers]
    epochs = int(epochs)
    if epochs <= 0:
        raise ValueError(f"epochs must be positive; got {epochs}")
    if len(bers) == 0:
        raise ValueError("bers must be non-empty")
    reps = (epochs + len(bers) - 1) // len(bers)
    seq = (bers * reps)[:epochs]
    rng = np.random.default_rng(int(seed))
    rng.shuffle(seq)
    return [int(x) for x in seq]


def _apply_center_only_task_semantics(ov: Dict[str, Any]) -> None:
    ov.setdefault("data", {})
    ov["data"].update(
        {
            "target_mode": "center",
            "label_mode": "center",
            "y_mode": "center",
            "target_scope": "center",
            "label_scope": "center",
            "y_scope": "center",
            "predict_center": True,
            "predict_window": False,
            "window_out": False,
            "return_window_targets": False,
            "center_only": True,
        }
    )
    ov.setdefault("training", {})
    ov["training"].update(
        {"predict_center": True, "predict_window": False, "window_out": False, "center_only": True}
    )
    ov.setdefault("evaluation", {})
    ov["evaluation"].update(
        {"target_mode": "center", "predict_center": True, "predict_window": False, "center_only": True}
    )
    ov["target_mode"] = "center"
    ov["predict_center"] = True
    ov["predict_window"] = False
    ov["window_out"] = False
    ov["center_only"] = True


def _apply_rmse_eval_flags(ov: Dict[str, Any], eval_n_per_ber: int) -> None:
    ov.setdefault("evaluation", {})
    if isinstance(ov["evaluation"], dict):
        ov["evaluation"]["n_per_ber"] = int(eval_n_per_ber)
        ov["evaluation"]["use_stratified"] = True
        ov["evaluation"]["eval_mode"] = "rmse"
        ov["evaluation"]["metric_mode"] = "rmse"
        ov["evaluation"]["force_rmse"] = True
    ov["eval_use_stratified"] = True
    ov["eval_mode"] = "rmse"
    ov["metric_mode"] = "rmse"
    ov["force_rmse"] = True


def _force_standard_trainer(ov: Dict[str, Any]) -> None:
    """
    REQUIRED: Force the standard trainer (like exp0.py).
    - Disables round-robin and hard-mining even if user passes flags.
    """
    ov.setdefault("training", {})
    tr = ov["training"]

    # Force trainer selection
    tr["trainer"] = "standard"
    tr["trainer_type"] = "standard"
    tr["train_loop"] = "standard"
    tr["mode"] = "standard"

    # Force off RR
    tr.pop("round_robin", None)
    tr["round_robin"] = {"enabled": False}

    # Force off HM
    ov.pop("hard_mining", None)
    tr["hard_mining"] = False
    tr["hard_mining_enabled"] = False
    tr["use_hard_mining"] = False


# =============================================================================
# Eval parsing
# =============================================================================

def _parse_eval_per_ber_rmse(eval_per_ber_csv: str) -> Tuple[List[Dict[str, Any]], float]:
    if not os.path.isfile(eval_per_ber_csv):
        return [], float("nan")
    rows: List[Dict[str, Any]] = []
    try:
        if pd is not None:
            df = pd.read_csv(eval_per_ber_csv)
            if df is None or df.empty:
                return [], float("nan")
            cols = set(df.columns)

            def _colpick(cands: List[str]) -> Optional[str]:
                for c in cands:
                    if c in cols:
                        return c
                return None

            ber_col = _colpick(["ber", "BER"])
            mean_col = _colpick(["mean_rmse", "rmse_model_mean", "rmse_mu_mean", "rmse_mean", "rmse"])
            std_col = _colpick(["std_rmse", "rmse_model_std", "rmse_mu_std", "rmse_std", "std"])
            n_col = _colpick(["n", "count", "count_rmse", "n_eval"])
            min_col = _colpick(["min", "rmse_min"])
            max_col = _colpick(["max", "rmse_max"])
            if ber_col is None:
                return [], float("nan")

            for _, r in df.iterrows():
                ber = _to_int(r.get(ber_col, None))
                n_eval = _to_int(r.get(n_col, 0), default=0) if n_col else 0
                rows.append(
                    {
                        "ber": ber,
                        "n_eval": n_eval,
                        "mean_rmse": _to_float(r.get(mean_col, None)) if mean_col else float("nan"),
                        "std_rmse": _to_float(r.get(std_col, None)) if std_col else float("nan"),
                        "min_rmse": _to_float(r.get(min_col, None)) if min_col else float("nan"),
                        "max_rmse": _to_float(r.get(max_col, None)) if max_col else float("nan"),
                    }
                )
        else:
            with open(eval_per_ber_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                raw = list(reader)
            if not raw:
                return [], float("nan")
            cols = set(raw[0].keys())

            def _colpick(cands: List[str]) -> Optional[str]:
                for c in cands:
                    if c in cols:
                        return c
                return None

            ber_col = _colpick(["ber", "BER"])
            mean_col = _colpick(["mean_rmse", "rmse_model_mean", "rmse_mu_mean", "rmse_mean", "rmse"])
            std_col = _colpick(["std_rmse", "rmse_model_std", "rmse_mu_std", "rmse_std", "std"])
            n_col = _colpick(["n", "count", "count_rmse", "n_eval"])
            min_col = _colpick(["min", "rmse_min"])
            max_col = _colpick(["max", "rmse_max"])
            if ber_col is None or mean_col is None:
                return [], float("nan")

            for r in raw:
                rows.append(
                    {
                        "ber": _to_int(r.get(ber_col, None)),
                        "n_eval": _to_int(r.get(n_col, 0), default=0) if n_col else 0,
                        "mean_rmse": _to_float(r.get(mean_col, None)),
                        "std_rmse": _to_float(r.get(std_col, None)) if std_col else float("nan"),
                        "min_rmse": _to_float(r.get(min_col, None)) if min_col else float("nan"),
                        "max_rmse": _to_float(r.get(max_col, None)) if max_col else float("nan"),
                    }
                )

        v = [float(r["mean_rmse"]) for r in rows if math.isfinite(float(r.get("mean_rmse", float("nan"))))]
        overall = float(np.mean(v)) if v else float("nan")
        return rows, overall
    except Exception as e:
        print(f"[WARN] Failed parsing {eval_per_ber_csv}: {e}")
        return [], float("nan")


# =============================================================================
# Bit plot generation (ported from exp0.py)
# =============================================================================

def _read_npz_u32_pair(npz_path: str, max_rows: int = 3600) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path) as z:
        files = set(z.files)
        if "lat_u32" not in files:
            raise ValueError(f"[NPZ] missing 'lat_u32': {npz_path}")
        if "clean_lat_u32" not in files:
            raise ValueError(f"[NPZ] missing 'clean_lat_u32': {npz_path}")
        noisy = np.asarray(z["lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]
        clean = np.asarray(z["clean_lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]
    n = min(int(noisy.shape[0]), int(clean.shape[0]))
    return noisy[:n], clean[:n]


def _u32_to_bits_T32(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.uint32).reshape(-1)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    return ((u[:, None] >> shifts) & np.uint32(1)).astype(np.float32)


def _pack_bits_T32_to_u32(bits_T32: np.ndarray) -> np.ndarray:
    b = (np.asarray(bits_T32) > 0.5).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    u64 = np.sum(b * (np.uint32(1) << shifts), axis=1, dtype=np.uint64)
    return u64.astype(np.uint32)


def _make_center_windows(bits_T32: np.ndarray, win_T: int) -> np.ndarray:
    bits = np.asarray(bits_T32, dtype=np.float32)
    T = int(bits.shape[0])
    half = win_T // 2
    bits_pad = np.pad(bits, pad_width=((half, half), (0, 0)), mode="constant", constant_values=0.0)
    s0, s1 = bits_pad.strides
    out_shape = (T, int(win_T), 32)
    out_strides = (s0, s0, s1)
    windows = np.lib.stride_tricks.as_strided(bits_pad, shape=out_shape, strides=out_strides)
    return np.array(windows, copy=False)


def _extract_reconstruction_from_output(out: Any, win_T: int) -> np.ndarray:
    if isinstance(out, np.ndarray):
        return out

    if isinstance(out, dict):
        for key in ["recon_x", "reconstruction", "decoded", "output", "x_recon"]:
            if key in out:
                return np.asarray(out[key])

        for _k, val in out.items():
            try:
                arr = np.asarray(val)
                if arr.ndim == 3 and arr.shape[1] == win_T and arr.shape[2] == 32:
                    return arr
            except Exception:
                continue

        raise ValueError(f"Could not find reconstruction in dict with keys: {list(out.keys())}")

    if isinstance(out, (tuple, list)):
        if len(out) > 0:
            try:
                arr = np.asarray(out[0])
                if arr.ndim == 3:
                    return arr
            except Exception:
                pass

        for elem in out:
            try:
                arr = np.asarray(elem)
                if arr.ndim == 3 and arr.shape[1] == win_T and arr.shape[2] == 32:
                    return arr
            except Exception:
                continue

        raise ValueError(f"Could not find reconstruction in tuple/list with {len(out)} elements")

    raise ValueError(f"Unknown model output format: {type(out)}")


def _predict_bits_center_stitch(model, noisy_bits: np.ndarray, *, win_T: int, batch_size: int, stride: int) -> np.ndarray:
    windows = _make_center_windows(noisy_bits, win_T=win_T)
    idx = np.arange(0, windows.shape[0], max(int(stride), 1), dtype=np.int64)
    windows_s = windows[idx]

    half = win_T // 2
    pred_bits = np.zeros_like(noisy_bits, dtype=np.float32)

    n = int(windows_s.shape[0])
    for i0 in range(0, n, int(batch_size)):
        xb = windows_s[i0 : i0 + int(batch_size)]
        out = model(xb, training=False)
        recon = _extract_reconstruction_from_output(out, win_T)
        recon = np.asarray(recon)

        if recon.ndim != 3 or recon.shape[1] != win_T or recon.shape[2] != 32:
            raise RuntimeError(f"Unexpected recon shape {recon.shape}, expected (B,{win_T},32)")

        centers = recon[:, half, :]
        pred_bits[idx[i0 : i0 + centers.shape[0]]] = centers.astype(np.float32, copy=False)

    if stride > 1:
        last = pred_bits[idx[0]].copy()
        idx_set = set(idx.tolist())
        for t in range(pred_bits.shape[0]):
            if t in idx_set:
                last = pred_bits[t].copy()
            else:
                pred_bits[t] = last

    return (pred_bits > 0.5).astype(np.float32)


def _save_bitview_png(noisy_bits, clean_bits, pred_bits, out_png, title_suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as _np

    def _img_lsb_first(bits_T32: _np.ndarray) -> _np.ndarray:
        # bits_T32 is (T,32) where col0 is bit0 (LSB). We want rows bit31..0.
        return bits_T32[:, ::-1].T

    def _img_msb_first(bits_T32: _np.ndarray) -> _np.ndarray:
        return bits_T32.T

    noisy_bits = _np.asarray(noisy_bits, dtype=_np.float32)
    clean_bits = _np.asarray(clean_bits, dtype=_np.float32)
    pred_bits = _np.asarray(pred_bits, dtype=_np.float32)

    d_lsb = float(_np.mean(_np.abs(noisy_bits - pred_bits)))
    d_msb = float(_np.mean(_np.abs(noisy_bits[:, ::-1] - pred_bits)))
    pred_is_msb_first = (d_msb < d_lsb)

    A = _img_lsb_first(noisy_bits)
    B = _img_lsb_first(clean_bits)
    C = _img_msb_first(pred_bits) if pred_is_msb_first else _img_lsb_first(pred_bits)

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), dpi=150, constrained_layout=True)
    for ax, img, title in [
        (axes[0], A, f"Noisy (bit-view){title_suffix}"),
        (axes[1], B, f"Clean/Target (bit-view){title_suffix}"),
        (axes[2], C, f"Predicted (bit-view, center-stitch){title_suffix}"),
    ]:
        ax.imshow(img, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_ylabel("bit (31..0)")
    axes[2].set_xlabel("timestep")

    ensure_dirs(os.path.dirname(out_png))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _find_best_weights(run_dir: str) -> str:
    p = os.path.join(run_dir, "ckpt", "best.weights.h5")
    if os.path.isfile(p):
        return p
    ckpt_dir = os.path.join(run_dir, "ckpt")
    if os.path.isdir(ckpt_dir):
        cands = sorted([os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".weights.h5")])
        if cands:
            return cands[0]
    raise RuntimeError(f"Could not find best weights under: {run_dir}/ckpt")


def _extract_trained_window_size(cfg: Dict[str, Any]) -> int:
    if "input_shape" in cfg and isinstance(cfg["input_shape"], (list, tuple)) and len(cfg["input_shape"]) >= 1:
        return int(cfg["input_shape"][0])
    if "model" in cfg and isinstance(cfg["model"], dict) and "input_shape" in cfg["model"]:
        ish = cfg["model"]["input_shape"]
        if isinstance(ish, (list, tuple)) and len(ish) >= 1:
            return int(ish[0])
    if "encoder" in cfg and isinstance(cfg["encoder"], dict) and "input_shape" in cfg["encoder"]:
        ish = cfg["encoder"]["input_shape"]
        if isinstance(ish, (list, tuple)) and len(ish) >= 1:
            return int(ish[0])
    return 33


def _normalize_cfg_for_build(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(cfg)
    if "input_shape" not in out or not isinstance(out.get("input_shape"), (list, tuple)) or len(out["input_shape"]) < 2:
        T = _extract_trained_window_size(cfg)
        out["input_shape"] = [int(T), 32]
    if "model_type" not in out:
        out["model_type"] = str(out.get("model", {}).get("type", out.get("model_type", "cnn")))
    return out


def _load_model_with_weights(run_dir: str) -> Tuple[Any, int, Dict[str, Any]]:
    from models.vae_builder import build_vae

    eff_cfg_path = os.path.join(run_dir, "effective_config.json")
    if not os.path.isfile(eff_cfg_path):
        raise RuntimeError(f"Missing effective_config.json: {eff_cfg_path}")

    with open(eff_cfg_path, "r") as f:
        cfg = json.load(f)

    cfg2 = _normalize_cfg_for_build(cfg)
    window_T = int(cfg2["input_shape"][0])
    model = build_vae(cfg2)

    dummy = np.zeros((1, window_T, 32), dtype=np.float32)
    _ = model(dummy, training=True)
    _ = model(dummy, training=False)
    model.build(input_shape=(None, window_T, 32))

    weights_path = _find_best_weights(run_dir)
    model.load_weights(weights_path)
    return model, window_T, cfg2


def _build_fixed_eval_manifest(
    clean_dir: str,
    noise_dir: str,
    bers: List[int],
    k_per_ber: int,
    seed: int,
    out_csv: str,
    strict_k: bool = False,
) -> List[Dict[str, str]]:
    """
    Build a fixed (BER, noise_npz, clean_path) manifest.
    For plots we only need NPZ noise files; we still keep clean_path for completeness.
    """
    bers = [int(b) for b in bers]
    k_per_ber = int(k_per_ber)
    if k_per_ber <= 0:
        raise ValueError(f"k_per_ber must be positive; got {k_per_ber}")

    clean_dir = os.path.abspath(clean_dir)
    noise_dir = os.path.abspath(noise_dir)

    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir}")

    rng = random.Random(int(seed))

    def _ber_from_path(p: str) -> Optional[int]:
        m = re.search(r"BER(\d{1,3})", os.path.basename(p))
        return int(m.group(1)) if m else None

    def _clean_from_npz(noise_npz: str) -> Optional[str]:
        try:
            z = np.load(noise_npz, allow_pickle=True)
        except Exception:
            return None
        if "source_clean_csv" not in z.files:
            return None
        src = z["source_clean_csv"]
        if isinstance(src, np.ndarray):
            src = src.tolist()
        src = str(src)
        if os.path.isfile(src):
            return src
        if src and (not os.path.isabs(src)):
            rel = os.path.abspath(os.path.join(REPO_ROOT, src))
            if os.path.isfile(rel):
                return rel
        base = os.path.basename(src)
        cand = os.path.join(clean_dir, base)
        if os.path.isfile(cand):
            return cand
        return None

    rows: List[Dict[str, str]] = []

    for ber in bers:
        cand: List[str] = []
        for root, _, files in os.walk(noise_dir):
            for f in files:
                if f.endswith(".npz") and (f"BER{ber}" in f or f"BER{ber:02d}" in f):
                    cand.append(os.path.join(root, f))
        cand = sorted(set(cand))
        if len(cand) == 0:
            raise RuntimeError(f"No NPZ noise candidates found for BER{ber} in {noise_dir}")

        rng.shuffle(cand)

        kept = 0
        for noise_path in cand:
            if kept >= k_per_ber:
                break
            b = _ber_from_path(noise_path)
            if b is None or int(b) != int(ber):
                continue
            clean_path = _clean_from_npz(noise_path)
            if not clean_path or (not os.path.isfile(clean_path)):
                # plots can still work without clean_path because NPZ contains clean_lat_u32,
                # but we keep the manifest strict by default (set strict_k=False to allow)
                if strict_k:
                    continue
            rows.append({"ber": str(ber), "noise_path": str(noise_path), "clean_path": str(clean_path or "")})
            kept += 1

        if strict_k and kept < k_per_ber:
            example = cand[0]
            raise RuntimeError(
                f"BER{ber}: only paired {kept}/{k_per_ber} items.\n"
                f"Example noise: {example}\n"
                f"Hint: ensure NPZ contains source_clean_csv OR set strict_k=False."
            )
        if kept == 0:
            example = cand[0]
            raise RuntimeError(
                f"Found noise files for BER{ber} but none usable.\n"
                f"Example noise: {example}\n"
                f"Hint: ensure NPZ contains clean_lat_u32 (required) and ideally source_clean_csv."
            )

    ensure_dirs(os.path.dirname(out_csv))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ber", "noise_path", "clean_path"])
        w.writeheader()
        w.writerows(rows)

    return rows


def _select_one_npz_per_ber(eval_rows: List[Dict[str, str]], bers: List[int]) -> Dict[int, str]:
    ber_files: Dict[int, str] = {}
    for ber in bers:
        cands = [r for r in eval_rows if int(r.get("ber", -1)) == ber and r.get("noise_path", "").endswith(".npz")]
        if not cands:
            print(f"[WARN] No NPZ files found for BER{ber} in eval manifest")
            continue
        ber_files[ber] = cands[0]["noise_path"]
        print(f"[INFO] Selected for BER{ber} plots: {os.path.basename(ber_files[ber])}")
    return ber_files


def _generate_bit_plots_for_run(
    run_dir: str,
    ber_files: Dict[int, str],
    batch_size: int = 32,
    stride: int = 1,
    max_rows: int = 600,
) -> Dict[int, str]:
    print(f"\n[BITPLOTS] Generating for {run_dir}")
    try:
        model, window_T, _cfg2 = _load_model_with_weights(run_dir)
    except Exception as e:
        print(f"[ERROR] Failed to load model for bitplots: {e}")
        return {}

    plots_dir = os.path.join(run_dir, "bitplots")
    ensure_dirs(plots_dir)

    generated: Dict[int, str] = {}
    for ber, npz_path in sorted(ber_files.items()):
        try:
            print(f"[BITPLOTS] BER{ber}: {os.path.basename(npz_path)}")
            noisy_u32, clean_u32 = _read_npz_u32_pair(npz_path, max_rows=max_rows)
            noisy_bits = _u32_to_bits_T32(noisy_u32)
            clean_bits = _u32_to_bits_T32(clean_u32)

            pred_bits = _predict_bits_center_stitch(
                model,
                noisy_bits,
                win_T=window_T,
                batch_size=batch_size,
                stride=stride,
            )

            out_png = os.path.join(plots_dir, f"bitview_BER{ber}.png")
            _save_bitview_png(noisy_bits, clean_bits, pred_bits, out_png, title_suffix=f" - BER{ber}")
            print(f"[BITPLOTS] Saved: {out_png}")
            generated[ber] = out_png

            out_npz = os.path.join(plots_dir, f"pred_BER{ber}.npz")
            pred_u32 = _pack_bits_T32_to_u32(pred_bits)
            np.savez_compressed(
                out_npz,
                noisy_u32=noisy_u32,
                clean_u32=clean_u32,
                pred_u32=pred_u32,
                noisy_bits=noisy_bits,
                clean_bits=clean_bits,
                pred_bits=pred_bits,
            )
        except Exception as e:
            print(f"[ERROR] Bitplot failed for BER{ber}: {e}")
            import traceback
            traceback.print_exc()
            continue

    return generated


# =============================================================================
# Runner probing
# =============================================================================

@dataclass
class RunnerInfo:
    runner_path: str
    python_exe: str
    flags: List[str]


def _get_runner_info(runner_path: str, python_exe: str) -> RunnerInfo:
    try:
        proc = subprocess.run(
            [python_exe, runner_path, "-h"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        help_text = proc.stdout or ""
    except Exception:
        help_text = ""

    flags: List[str] = []
    for tok in help_text.replace("\n", " ").split():
        if tok.startswith("--") and len(tok) > 2:
            t = tok.strip(",)];")
            if t.startswith("--"):
                flags.append(t)

    seen = set()
    uniq: List[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return RunnerInfo(runner_path=os.path.abspath(runner_path), python_exe=python_exe, flags=uniq)


def _runner_supports(ri: RunnerInfo, flag: str) -> bool:
    return flag in set(ri.flags)


# =============================================================================
# Override builder (forced RMSE + forced standard trainer + forced eval flags)
# =============================================================================

def _build_override_dict(
    *,
    run_name: str,
    out_root_abs: str,
    out_dir_abs: str,
    clean_dir_abs: str,
    noise_dir_abs: str,
    seed: int,
    epochs: int,
    batch_size: int,
    max_train_windows: Optional[int],
    bers: List[int],
    eval_n_per_ber: int,
    force_early_stop: Optional[bool],
    early_stop_patience: Optional[int],
    early_stop_min_delta: Optional[float],
    early_stop_monitor: Optional[str],
) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}
    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)

    # ---------------- Loss: FORCE RMSE ----------------
    ov["loss"] = {"recon_type": "rmse", "loss_type": "rmse", "name": "rmse", "metric": "rmse", "objective": "rmse"}
    ov["recon_type"] = "rmse"
    ov["loss_type"] = "rmse"

    # ---------------- Paths ----------------
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs),
        "noise_dir": str(noise_dir_abs),
    }
    ov["output_dir"] = str(out_dir_abs)
    ov["clean_dir"] = str(clean_dir_abs)
    ov["noise_dir"] = str(noise_dir_abs)
    ov["train_noise_dir"] = str(noise_dir_abs)
    ov["data"] = {
        "clean_dir": str(clean_dir_abs),
        "noise_dir": str(noise_dir_abs),
        "train_noise_dir": str(noise_dir_abs),
    }

    # ---------------- Training (base) ----------------
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "balance_ber": True,
        "train_bers": [int(b) for b in bers],
        "mode": "standard",
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)

    ov["training"] = tr
    ov["epochs"] = int(epochs)
    ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)

    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    # ---------------- Early stop forcing + hyperparams (optional) ----------------
    if (
        force_early_stop is not None
        or early_stop_patience is not None
        or early_stop_min_delta is not None
        or (early_stop_monitor is not None and str(early_stop_monitor).strip() != "")
    ):
        ov.setdefault("early_stop", {})
        if isinstance(ov["early_stop"], dict):
            if force_early_stop is not None:
                ov["early_stop"]["enabled"] = bool(force_early_stop)
            if early_stop_patience is not None:
                ov["early_stop"]["patience"] = int(early_stop_patience)
            if early_stop_min_delta is not None:
                ov["early_stop"]["min_delta"] = float(early_stop_min_delta)
            if early_stop_monitor is not None and str(early_stop_monitor).strip():
                ov["early_stop"]["monitor"] = str(early_stop_monitor).strip()
            ov["early_stop"].setdefault("restore_best_weights", True)

        ov.setdefault("training", {})
        if isinstance(ov["training"], dict):
            ov["training"].setdefault("early_stop", {})
            if isinstance(ov["training"]["early_stop"], dict):
                if force_early_stop is not None:
                    ov["training"]["early_stop"]["enabled"] = bool(force_early_stop)
                if early_stop_patience is not None:
                    ov["training"]["early_stop"]["patience"] = int(early_stop_patience)
                if early_stop_min_delta is not None:
                    ov["training"]["early_stop"]["min_delta"] = float(early_stop_min_delta)
                if early_stop_monitor is not None and str(early_stop_monitor).strip():
                    ov["training"]["early_stop"]["monitor"] = str(early_stop_monitor).strip()
                ov["training"]["early_stop"].setdefault("restore_best_weights", True)

    # ---------------- Evaluation: FORCE RMSE + stratified ----------------
    _apply_rmse_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # ---------------- Center-only semantics ----------------
    _apply_center_only_task_semantics(ov)

    # ---------------- REQUIRED: Standard trainer ----------------
    _force_standard_trainer(ov)

    return ov


# =============================================================================
# Jobs + execution
# =============================================================================

@dataclass
class Job:
    run_name: str
    config_name: str
    config_path: str
    out_dir: str
    override_path: str
    seed: int


@dataclass
class ActiveJob:
    job: Job
    gpu_id: str
    proc: subprocess.Popen
    start_ts: float
    log_path: str


def _spawn_job(
    *,
    ri: RunnerInfo,
    job: Job,
    gpu_id: str,
    epochs: int,
    batch_size: int,
    max_train_windows: Optional[int],
    eval_n_per_ber: int,
    force_no_early_stop_flag: bool,
) -> ActiveJob:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    ensure_dirs(job.out_dir)
    log_path = os.path.join(job.out_dir, "runner_stdout.log")
    lf = open(log_path, "w", encoding="utf-8", errors="replace")

    cmd = [
        ri.python_exe,
        "-u",
        ri.runner_path,
        "--config",
        job.config_path,
        "--config_override",
        job.override_path,
        "--run_name",
        job.run_name,
        "--epochs",
        str(int(epochs)),
        "--eval_n_per_ber",
        str(int(eval_n_per_ber)),
        "--batch_size",
        str(int(batch_size)),
    ]
    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]

    if force_no_early_stop_flag and _runner_supports(ri, "--no_early_stop"):
        cmd += ["--no_early_stop"]

    # NOTE: We intentionally do NOT pass RR/HM flags here. Override forces standard.

    p = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    return ActiveJob(job=job, gpu_id=str(gpu_id), proc=p, start_ts=time.time(), log_path=log_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp1 XCA encoder sweep (Exp0-style).")

    ap.add_argument("--configs_dir", default=CFG_DIR_DEFAULT, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--runner", default=os.path.join("experiments", "exp_runner.py"), help="Path to exp_runner.py")
    ap.add_argument("--out_root", default=os.path.join("results", "exp1_xca"), help="Output root for runs")

    ap.add_argument("--epochs", type=int, default=30, help="Max epochs (default: 30)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    ap.add_argument("--max_train_windows", type=int, default=256, help="Max training windows (default: 256)")

    ap.add_argument("--eval_n_per_ber", type=int, default=100, help="Stratified eval windows per BER (default: 100)")
    ap.add_argument("--train_bers", type=str, default="10,20,30,40", help="Comma-separated training BERs.")

    # Back-compat flags (IGNORED; kept so old commands won't crash)
    ap.add_argument("--no_round_robin", action="store_true", help="(ignored) RR is always disabled (standard trainer).")
    ap.add_argument("--hard_mining", action="store_true", help="(ignored) HM is always disabled (standard trainer).")

    ap.add_argument("--early_stop", action="store_true", help="Force-enable early stopping via config_override.")
    ap.add_argument(
        "--no_early_stop",
        action="store_true",
        help="Force-disable early stopping via override (+ runner flag if supported).",
    )
    ap.add_argument("--early_stop_patience", type=int, default=None)
    ap.add_argument("--early_stop_min_delta", type=float, default=None)
    ap.add_argument("--early_stop_monitor", type=str, default=None)
    ap.add_argument("--early_stop_restore_best", action="store_true", help="(Compat) restore_best_weights=True")

    ap.add_argument("--repeats", type=int, default=1, help="Independent repeats per model (default: 1)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; seed = seed_base + rep (default: 1337)")

    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="Dashboard refresh seconds (TTY only). Default 120.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job in refresh. Default 40.")
    ap.add_argument("--dry_run", action="store_true", help="Create overrides and print plan, but do not execute.")

    # NEW: Bit plot controls
    ap.add_argument("--generate_plots", action="store_true", help="Generate bit plots after each successful run")
    ap.add_argument("--eval_manifest", type=str, default="", help="Optional fixed eval manifest CSV to reuse")
    ap.add_argument("--eval_k_per_ber", type=int, default=5, help="If manifest is auto-built: NPZ count per BER")
    ap.add_argument("--eval_seed", type=int, default=2026, help="Seed for eval manifest creation/selection")
    ap.add_argument("--regen_eval_manifest", action="store_true", help="Force regeneration of eval manifest under out_root")
    ap.add_argument("--eval_manifest_strict_k", action="store_true", help="Require strict k-per-ber pairing in manifest")

    ap.add_argument("--plot_batch_size", type=int, default=32, help="Batch size for plot inference")
    ap.add_argument("--plot_stride", type=int, default=1, help="Stride for plot inference")
    ap.add_argument("--plot_max_rows", type=int, default=600, help="Max rows to process for plots")

    args = ap.parse_args()
    if bool(args.early_stop) and bool(args.no_early_stop):
        raise ValueError("Choose at most one: --early_stop or --no_early_stop")

    configs_dir = os.path.abspath(args.configs_dir)
    runner_py = os.path.abspath(os.path.join(REPO_ROOT, args.runner) if not os.path.isabs(args.runner) else args.runner)
    out_root_abs = os.path.abspath(args.out_root)

    if not os.path.isdir(configs_dir):
        raise FileNotFoundError(f"--configs_dir not found: {configs_dir}")
    if not os.path.isfile(runner_py):
        raise FileNotFoundError(f"--runner not found: {runner_py}")

    base_yaml = os.path.join(configs_dir, "base.yaml")
    if not os.path.isfile(base_yaml):
        raise FileNotFoundError(f"base.yaml not found in configs_dir: {base_yaml}")

    ensure_dirs(out_root_abs)

    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip() != ""]
    if not gpu_ids:
        gpu_ids = ["0"]

    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    ri = _get_runner_info(runner_py, sys.executable)

    # Infer dirs from base+first config, then force if present
    sample_cfg_path = os.path.join(configs_dir, DEFAULT_CONFIGS[0])
    if not os.path.isfile(sample_cfg_path):
        raise FileNotFoundError(f"Missing expected config: {sample_cfg_path}")
    cfg0 = load_yaml(sample_cfg_path) or {}
    cfg0 = deep_update(load_yaml(base_yaml) or {}, cfg0)

    clean_dir_abs, noise_dir_abs = _forced_dirs_abs_or_fallback(cfg0)

    if not os.path.isdir(clean_dir_abs):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir_abs}")
    if not os.path.isdir(noise_dir_abs):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir_abs}")

    force_early_stop: Optional[bool] = None
    if bool(args.early_stop):
        force_early_stop = True
    elif bool(args.no_early_stop):
        force_early_stop = False

    # ---------------- Fixed eval manifest (for consistent plots) ----------------
    eval_rows: List[Dict[str, str]] = []
    eval_manifest_path = ""

    if args.eval_manifest:
        eval_manifest_path = os.path.abspath(args.eval_manifest)
        if not os.path.isfile(eval_manifest_path):
            raise FileNotFoundError(f"--eval_manifest not found: {eval_manifest_path}")
        if pd is None:
            raise RuntimeError("pandas is required to read --eval_manifest")
        eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")
    else:
        eval_manifest_path = os.path.join(out_root_abs, "eval_manifest.csv")
        if bool(args.regen_eval_manifest) or (not os.path.isfile(eval_manifest_path)):
            eval_rows = _build_fixed_eval_manifest(
                clean_dir=clean_dir_abs,
                noise_dir=noise_dir_abs,
                bers=bers,
                k_per_ber=int(args.eval_k_per_ber),
                seed=int(args.eval_seed),
                out_csv=eval_manifest_path,
                strict_k=bool(args.eval_manifest_strict_k),
            )
        else:
            if pd is None:
                raise RuntimeError("pandas is required to read existing eval_manifest.csv")
            eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")

    ber_files_for_plots = _select_one_npz_per_ber(eval_rows, bers)

    # ---------------- Build jobs ----------------
    jobs: List[Job] = []

    def _add_jobs_for_config(config_name: str) -> None:
        cfg_path = os.path.join(configs_dir, config_name)
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Missing config: {cfg_path}")

        base_name = config_name.replace("exp1_", "").replace(".yaml", "")
        for rep in range(max(1, int(args.repeats))):
            seed = int(args.seed_base) + int(rep)
            run_name = base_name if int(args.repeats) == 1 else f"{base_name}_rep{rep}"
            out_dir = os.path.abspath(os.path.join(out_root_abs, run_name))
            ensure_dirs(out_dir)

            override = _build_override_dict(
                run_name=run_name,
                out_root_abs=out_root_abs,
                out_dir_abs=out_dir,
                clean_dir_abs=clean_dir_abs,
                noise_dir_abs=noise_dir_abs,
                seed=seed,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                bers=bers,
                eval_n_per_ber=int(args.eval_n_per_ber),
                force_early_stop=force_early_stop,
                early_stop_patience=args.early_stop_patience,
                early_stop_min_delta=args.early_stop_min_delta,
                early_stop_monitor=args.early_stop_monitor,
            )

            # Compat: ensure restore_best_weights=True if requested
            if bool(args.early_stop_restore_best):
                override.setdefault("early_stop", {})
                if isinstance(override["early_stop"], dict):
                    override["early_stop"]["restore_best_weights"] = True
                override.setdefault("training", {})
                if isinstance(override["training"], dict):
                    override["training"].setdefault("early_stop", {})
                    if isinstance(override["training"]["early_stop"], dict):
                        override["training"]["early_stop"]["restore_best_weights"] = True

            override_path = os.path.join(out_dir, "config_override.json")
            with open(override_path, "w", encoding="utf-8") as f:
                json.dump(override, f, indent=2, sort_keys=True)

            jobs.append(
                Job(
                    run_name=run_name,
                    config_name=config_name,
                    config_path=cfg_path,
                    out_dir=out_dir,
                    override_path=override_path,
                    seed=seed,
                )
            )

    for cn in DEFAULT_CONFIGS:
        _add_jobs_for_config(cn)

    total_jobs = len(jobs)
    if total_jobs == 0:
        print("[INFO] No jobs to run. Exiting.")
        return

    print("=" * 90)
    print("EXP1 (XCA encoder sweep) - Exp0-style orchestrator")
    print("=" * 90)
    print(f"[INFO] Runner: {ri.runner_path}")
    print(f"[INFO] GPUs: {gpu_ids} (parallel slots={len(gpu_ids)})")
    print(f"[INFO] out_root: {out_root_abs}")
    print(f"[INFO] FORCED clean_dir: {clean_dir_abs}")
    print(f"[INFO] FORCED noise_dir: {noise_dir_abs}")
    print(f"[INFO] train_bers: {bers}")
    print(f"[INFO] epochs(max)={int(args.epochs)} batch_size={int(args.batch_size)} max_train_windows={int(args.max_train_windows)}")
    print(f"[INFO] TRAINER FORCED: standard (RR/HM disabled)")
    print(f"[INFO] loss.recon_type=rmse (forced)")
    if force_early_stop is None:
        print("[INFO] early_stop: not forced by wrapper (runner/config decides)")
    else:
        print(f"[INFO] early_stop forced by wrapper: {force_early_stop}")
    print(f"[INFO] eval: stratified per BER, metric=RMSE, n_per_ber={int(args.eval_n_per_ber)}")
    print(f"[INFO] bitplots: generate_plots={bool(args.generate_plots)} eval_manifest={eval_manifest_path}")
    print(f"[INFO] total_runs={total_jobs}")
    print("=" * 90)
    print()

    if bool(args.dry_run):
        print("[DRY RUN] Overrides written. Jobs planned:")
        for j in jobs:
            print(f"  - {j.run_name:>28}  config={j.config_name:<30} seed={j.seed:<6} out={j.out_dir}")
        return

    pending: List[Job] = list(jobs)
    active: Dict[str, ActiveJob] = {}
    completed = 0

    run_manifest: List[Dict[str, Any]] = []
    per_ber_rows_all: List[Dict[str, Any]] = []

    t0 = time.time()
    last_refresh = 0.0
    refresh_s = max(5, int(args.refresh_s))
    tail_lines = max(5, int(args.tail_lines))

    def _refresh_dashboard() -> None:
        nonlocal completed
        if not sys.stdout.isatty():
            return
        _clear_screen()
        elapsed = time.time() - t0
        print("=" * 90)
        print("EXP1 XCA RUN DASHBOARD")
        print("=" * 90)
        print(f"[TIME] elapsed_min={elapsed/60.0:.1f}   completed={completed}/{total_jobs}   pending={len(pending)}")
        print("-" * 90)

        if not active:
            print("[ACTIVE] <none>")
        else:
            for gid in gpu_ids:
                a = active.get(gid, None)
                if a is None:
                    print(f"[GPU {gid}] <idle>")
                    continue
                rc = a.proc.poll()
                st = time.time() - a.start_ts
                last = _last_nonempty_line(a.log_path)
                print(
                    f"[GPU {gid}] pid={a.proc.pid}  run={a.job.run_name}  "
                    f"elapsed_min={st/60.0:.1f}  rc={rc if rc is not None else 'RUN'}"
                )
                print(f"         last: {last[:200] if last else '<no output yet>'}")

        print("-" * 90)
        for gid in gpu_ids:
            a = active.get(gid, None)
            if a is None:
                continue
            print(f"[TAIL GPU {gid}] {a.job.run_name}  ({a.log_path})")
            lines = _tail_file(a.log_path, n_lines=tail_lines)
            if not lines:
                print("<no log output yet>")
            else:
                for ln in lines:
                    sys.stdout.write(ln)
            print("-" * 90)
        sys.stdout.flush()

    def _finalize_job(a: ActiveJob) -> None:
        nonlocal completed
        rc = int(a.proc.returncode) if a.proc.returncode is not None else -999
        elapsed_s = time.time() - a.start_ts

        eval_per_ber = os.path.join(a.job.out_dir, "eval_per_ber.csv")
        ber_rows, overall_rmse = _parse_eval_per_ber_rmse(eval_per_ber)

        # Bit plots after eval (REQUIRED)
        plots_generated = 0
        plot_bers = ""
        if rc == 0 and bool(args.generate_plots) and ber_files_for_plots:
            try:
                plots = _generate_bit_plots_for_run(
                    run_dir=a.job.out_dir,
                    ber_files=ber_files_for_plots,
                    batch_size=int(args.plot_batch_size),
                    stride=int(args.plot_stride),
                    max_rows=int(args.plot_max_rows),
                )
                plots_generated = len(plots) if plots else 0
                plot_bers = ",".join(str(b) for b in sorted(plots.keys())) if plots else ""
            except Exception as e:
                print(f"[ERROR] Bitplot generation failed for {a.job.run_name}: {e}")

        mrow: Dict[str, Any] = {
            "timestamp": _now_iso(),
            "run_name": a.job.run_name,
            "config": a.job.config_name,
            "seed": int(a.job.seed),
            "gpu_id": str(a.gpu_id),
            "return_code": int(rc),
            "elapsed_s": float(elapsed_s),
            "out_dir": a.job.out_dir,
            "runner_log": a.log_path,
            "requested_recon_type": "rmse",
            "requested_eval_mode": "rmse",
            "trainer_forced": "standard",
            "early_stop_forced": (None if force_early_stop is None else bool(force_early_stop)),
            "early_stop_patience": (None if args.early_stop_patience is None else int(args.early_stop_patience)),
            "early_stop_min_delta": (None if args.early_stop_min_delta is None else float(args.early_stop_min_delta)),
            "early_stop_monitor": (None if args.early_stop_monitor is None else str(args.early_stop_monitor)),
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
            "plots_generated": int(plots_generated),
            "plot_bers": str(plot_bers),
            "eval_manifest": str(eval_manifest_path),
        }
        mrow["status"] = "ok" if (rc == 0 and ber_rows) else ("run_failed" if rc != 0 else "missing_eval")
        run_manifest.append(mrow)

        for r in ber_rows:
            per_ber_rows_all.append(
                {
                    "run_name": a.job.run_name,
                    "config": a.job.config_name,
                    "seed": int(a.job.seed),
                    "gpu_id": str(a.gpu_id),
                    "ber": int(r.get("ber", 0)),
                    "n_eval": int(r.get("n_eval", 0)),
                    "mean_rmse": float(r.get("mean_rmse", float("nan"))),
                    "std_rmse": float(r.get("std_rmse", float("nan"))),
                    "min_rmse": float(r.get("min_rmse", float("nan"))),
                    "max_rmse": float(r.get("max_rmse", float("nan"))),
                }
            )

        completed += 1

    while pending or active:
        for gid in gpu_ids:
            if gid in active:
                continue
            if not pending:
                break
            job = pending.pop(0)
            aj = _spawn_job(
                ri=ri,
                job=job,
                gpu_id=gid,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                eval_n_per_ber=int(args.eval_n_per_ber),
                force_no_early_stop_flag=bool(args.no_early_stop),
            )
            active[gid] = aj

        now = time.time()
        if sys.stdout.isatty() and (now - last_refresh) >= float(refresh_s):
            last_refresh = now
            _refresh_dashboard()

        finished_gids: List[str] = []
        for gid, aj in list(active.items()):
            if aj.proc.poll() is not None:
                finished_gids.append(gid)

        for gid in finished_gids:
            aj = active.pop(gid)
            try:
                _finalize_job(aj)
            except Exception as e:
                run_manifest.append(
                    {
                        "timestamp": _now_iso(),
                        "run_name": aj.job.run_name,
                        "config": aj.job.config_name,
                        "seed": int(aj.job.seed),
                        "gpu_id": str(aj.gpu_id),
                        "return_code": int(aj.proc.returncode) if aj.proc.returncode is not None else -999,
                        "elapsed_s": float(time.time() - aj.start_ts),
                        "out_dir": aj.job.out_dir,
                        "runner_log": aj.log_path,
                        "status": f"finalize_failed: {e}",
                    }
                )

        time.sleep(1.0)

    if sys.stdout.isatty():
        _refresh_dashboard()

    manifest_csv = os.path.join(out_root_abs, "exp1_run_manifest.csv")
    per_ber_csv = os.path.join(out_root_abs, "exp1_summary_per_ber_runs.csv")
    ensure_dirs(out_root_abs)

    try:
        if run_manifest:
            keys = sorted({k for r in run_manifest for k in r.keys()})
            with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in run_manifest:
                    w.writerow(r)
    except Exception as e:
        print(f"[WARN] Failed writing {manifest_csv}: {e}")

    try:
        if per_ber_rows_all:
            keys = ["run_name", "config", "seed", "gpu_id", "ber", "n_eval", "mean_rmse", "std_rmse", "min_rmse", "max_rmse"]
            with open(per_ber_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in sorted(per_ber_rows_all, key=lambda x: (x["config"], x["run_name"], x["ber"])):
                    w.writerow(r)
    except Exception as e:
        print(f"[WARN] Failed writing {per_ber_csv}: {e}")

    try:
        if pd is not None and per_ber_rows_all:
            df = pd.DataFrame(per_ber_rows_all)
            agg_csv = os.path.join(out_root_abs, "exp1_summary_per_ber.csv")
            overall_csv = os.path.join(out_root_abs, "exp1_summary_overall.csv")
            g = (
                df.groupby(["config", "ber"], dropna=False)["mean_rmse"]
                .agg(n="count", mean="mean", std="std", min="min", max="max")
                .reset_index()
            )
            g.to_csv(agg_csv, index=False)
            if run_manifest:
                mf = pd.DataFrame(run_manifest)
                mf["overall_rmse_mean_across_bers"] = pd.to_numeric(mf["overall_rmse_mean_across_bers"], errors="coerce")
                og = (
                    mf.groupby(["config"], dropna=False)["overall_rmse_mean_across_bers"]
                    .agg(n="count", mean="mean", std="std", min="min", max="max")
                    .reset_index()
                )
                og.to_csv(overall_csv, index=False)
    except Exception as e:
        print(f"[WARN] Failed writing aggregated summaries: {e}")

    total_time = time.time() - t0
    print()
    print("=" * 90)
    print("[DONE] Exp1 XCA sweep complete!")
    print("=" * 90)
    print(f"Results saved to: {out_root_abs}")
    print(f"Manifest: {manifest_csv}")
    print(f"Per-run per-BER: {per_ber_csv}")
    print(f"Eval manifest (for plots): {eval_manifest_path}")
    print(f"Total time: {total_time/60.0:.1f} min ({total_time/3600.0:.2f} hr)")
    print("=" * 90)


if __name__ == "__main__":
    main()
