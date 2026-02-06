#!/usr/bin/env python3
"""
experiments/exp0.py
----------------------------------------------------------------------
Experiment 0: Loss sweep runner

DROP-IN (updated 2026-02-05)
----------------------------------------------------------------------

What this drop-in guarantees (NEW):
1) ALWAYS uses STANDARD TRAINER (like exp_test_run.py)
   - No round-robin, no hard-mining, regardless of CLI flags.
   - Writes training.trainer="standard" and training.train_loop="standard".

2) Model persistence (NEW):
   - Relies on exp_runner checkpointing to produce ckpt/best.weights.h5
   - Additionally exports a reloadable SavedModel per run:
       <run_dir>/saved_model/
     This is produced by:
       - building model from effective_config.json
       - loading best.weights.h5
       - model.save(saved_model_dir)
     Includes:
       - saved_model_manifest.json
       - reload check (loads back once)

3) Bit plots (existing):
   - Noisy / Clean / Predicted for one shared NPZ per BER (optional via --generate_plots)

Notes:
- Keeps your fixed eval manifest behavior for fair comparison across losses.
- Uses current working directory for any temp output produced here (plots go under run_dir/bitplots).
"""

from __future__ import annotations

import os
import sys
import json
import copy
import argparse
import random
import csv
import re
import subprocess
import time
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

# ----------------------------------------------------------------------
# Repo path MUST be set before importing repo modules
# ----------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

from experiments.exp1_run import load_yaml, deep_update, ensure_dirs

FORCED_CLEAN_DIR_REL = os.path.join("data", "Clean")
FORCED_NOISE_DIR_REL = os.path.join("data", "Train_Validation")


# ========================================================================
# BIT PLOT GENERATION (adapted from exp_test_run.py)
# ========================================================================

def _read_npz_u32_pair(npz_path: str, max_rows: int = 3600) -> Tuple[np.ndarray, np.ndarray]:
    """Read noisy and clean u32 data from NPZ."""
    with np.load(npz_path) as z:
        files = set(z.files)
        if "lat_u32" not in files:
            raise ValueError(f"[NPZ] missing 'lat_u32': {npz_path}")
        if "clean_lat_u32" not in files:
            raise ValueError(f"[NPZ] missing 'clean_lat_u32': {npz_path}")

        noisy = np.asarray(z["lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]
        clean = np.asarray(z["clean_lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]

    N = min(int(noisy.shape[0]), int(clean.shape[0]))
    return noisy[:N], clean[:N]


def _u32_to_bits_T32(u: np.ndarray) -> np.ndarray:
    """Convert u32 array to (N, 32) bit array."""
    u = np.asarray(u, dtype=np.uint32).reshape(-1)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    bits = ((u[:, None] >> shifts) & np.uint32(1)).astype(np.float32)
    return bits


def _pack_bits_T32_to_u32(bits_T32: np.ndarray) -> np.ndarray:
    """Convert (N, 32) bit array back to u32."""
    b = (np.asarray(bits_T32) > 0.5).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    u64 = np.sum(b * (np.uint32(1) << shifts), axis=1, dtype=np.uint64)
    return u64.astype(np.uint32)


def _make_center_windows(bits_T32: np.ndarray, win_T: int) -> np.ndarray:
    """Create sliding windows centered on each position."""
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
    """Extract reconstruction tensor from model output."""
    if isinstance(out, np.ndarray):
        return out

    if isinstance(out, dict):
        for key in ["recon_x", "reconstruction", "decoded", "output", "x_recon"]:
            if key in out:
                return np.asarray(out[key])

        for key, val in out.items():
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
    """Run inference and stitch center predictions."""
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
    import numpy as np

    def _img_lsb_first(bits_T32: np.ndarray) -> np.ndarray:
        # bits_T32 is (T,32) where col 0 is bit0 (LSB)
        # We want rows as bit31..0 (top..bottom)
        return bits_T32[:, ::-1].T  # (32,T)

    def _img_msb_first(bits_T32: np.ndarray) -> np.ndarray:
        # bits_T32 is (T,32) where col 0 is bit31 (MSB)
        # We want rows as bit31..0 (top..bottom)
        return bits_T32.T  # already MSB..LSB down rows after transpose

    noisy_bits = np.asarray(noisy_bits, dtype=np.float32)
    clean_bits = np.asarray(clean_bits, dtype=np.float32)
    pred_bits  = np.asarray(pred_bits,  dtype=np.float32)

    # Auto-detect whether pred bits are msb-first or lsb-first by comparing to noisy
    d_lsb = float(np.mean(np.abs(noisy_bits - pred_bits)))
    d_msb = float(np.mean(np.abs(noisy_bits[:, ::-1] - pred_bits)))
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


# ========================================================================
# MODEL LOAD + SAVE (NEW)
# ========================================================================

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


def _export_saved_model(run_dir: str) -> Optional[str]:
    """
    Export a reloadable SavedModel under <run_dir>/saved_model and verify reload once.
    Returns saved_model_dir (string) on success; None on failure.
    """
    try:
        import tensorflow as tf  # noqa: F401
    except Exception:
        print("[WARN] TensorFlow not importable here; skipping SavedModel export.")
        return None

    saved_dir = os.path.join(run_dir, "saved_model")
    ensure_dirs(saved_dir)

    model, window_T, cfg2 = _load_model_with_weights(run_dir)

    # Export
    try:
        model.save(saved_dir, include_optimizer=False)
    except TypeError:
        # Older tf/keras may not accept include_optimizer
        model.save(saved_dir)

    # Write manifest
    man = {
        "saved_model_dir": saved_dir,
        "weights_source": _find_best_weights(run_dir),
        "window_T": int(window_T),
        "input_shape": cfg2.get("input_shape"),
        "effective_config": os.path.join(run_dir, "effective_config.json"),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(run_dir, "saved_model_manifest.json"), "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)

    # Reload check (fail fast)
    try:
        import tensorflow as tf
        _ = tf.keras.models.load_model(saved_dir)
    except Exception as e:
        print(f"[ERROR] SavedModel reload check FAILED: {e}")
        return None

    print(f"[MODEL] SavedModel exported + reload-verified: {saved_dir}")
    return saved_dir


def _generate_bit_plots_for_run(
    run_dir: str,
    ber_files: Dict[int, str],
    batch_size: int = 32,
    stride: int = 1,
    max_rows: int = 600,
) -> Dict[int, str]:
    """Generate bit plots for each BER using the trained model."""
    print(f"\n[BITPLOTS] Generating for {run_dir}")

    try:
        model, window_T, _cfg2 = _load_model_with_weights(run_dir)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return {}

    plots_dir = os.path.join(run_dir, "bitplots")
    ensure_dirs(plots_dir)

    generated: Dict[int, str] = {}

    for ber, npz_path in sorted(ber_files.items()):
        try:
            print(f"[BITPLOTS] Processing BER{ber}: {os.path.basename(npz_path)}")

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
            print(f"[ERROR] Failed to generate plot for BER{ber}: {e}")
            import traceback
            traceback.print_exc()
            continue

    return generated


# ========================================================================
# ORIGINAL EXP0 FUNCTIONS (preserved)
# ========================================================================

def _forced_dirs_abs_or_fallback(cfg: dict) -> Tuple[str, str]:
    forced_clean = os.path.abspath(os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL))
    forced_noise = os.path.abspath(os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL))
    if os.path.isdir(forced_clean) and os.path.isdir(forced_noise):
        return forced_clean, forced_noise
    return _guess_dirs_from_cfg(cfg)


def _canonical_clean_dir(clean_dir: str) -> str:
    if not clean_dir:
        return clean_dir
    cd = os.path.abspath(clean_dir)
    try:
        if os.path.isdir(cd) and os.path.basename(os.path.normpath(cd)) == "lla_u32_v1":
            maybe = os.path.join(cd, "clean_csv")
            if os.path.isdir(maybe):
                return maybe
    except Exception:
        pass
    return cd


def _dataset_root_from_clean_dir(clean_dir: str) -> str:
    if not clean_dir:
        return clean_dir
    cd = os.path.abspath(clean_dir)
    if os.path.basename(os.path.normpath(cd)) == "clean_csv":
        return os.path.abspath(os.path.join(cd, ".."))
    return cd


def _guess_dirs_from_cfg(cfg: dict) -> Tuple[str, str]:
    clean_dir = cfg.get("clean_dir") or (cfg.get("data", {}) or {}).get("clean_dir")
    noise_dir = (
        cfg.get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("noise_dir")
    )

    if not clean_dir:
        clean_dir = os.path.join("data", "datasets", "lla_u32_v1")
    if not noise_dir:
        noise_dir = os.path.join("data", "Train_Validation")

    clean_dir = _canonical_clean_dir(clean_dir)
    return os.path.abspath(clean_dir), os.path.abspath(noise_dir)


def _build_fixed_eval_manifest(
    clean_dir: str,
    noise_dir: str,
    bers: List[int],
    k_per_ber: int,
    seed: int,
    out_csv: str,
    strict_k: bool = False,
) -> List[Dict[str, str]]:
    import numpy as _np

    bers = [int(b) for b in bers]
    k_per_ber = int(k_per_ber)
    if k_per_ber <= 0:
        raise ValueError(f"k_per_ber must be positive; got {k_per_ber}")

    clean_dir = _canonical_clean_dir(clean_dir)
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
            z = _np.load(noise_npz, allow_pickle=True)
        except Exception:
            return None

        if "source_clean_csv" not in z.files:
            return None

        src = z["source_clean_csv"]
        if isinstance(src, _np.ndarray):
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

    try:
        clean_basenames = set(os.listdir(clean_dir))
    except Exception:
        clean_basenames = set()

    for ber in bers:
        cand: List[str] = []

        for root, _, files in os.walk(noise_dir):
            for f in files:
                if f.endswith(".npz") and (f"BER{ber}" in f or f"BER{ber:02d}" in f):
                    cand.append(os.path.join(root, f))

        for root, _, files in os.walk(noise_dir):
            for f in files:
                if (f.endswith(".csv.gz") or f.endswith(".gz") or f.endswith(".csv")) and (
                    f"BER{ber}" in f or f"BER{ber:02d}" in f
                ):
                    cand.append(os.path.join(root, f))

        cand = sorted(set(cand))
        if len(cand) == 0:
            raise RuntimeError(f"No noise candidates found for BER{ber} in {noise_dir}")

        rng.shuffle(cand)

        kept = 0
        for noise_path in cand:
            if kept >= k_per_ber:
                break

            b = _ber_from_path(noise_path)
            if b is None or int(b) != int(ber):
                continue

            clean_path = None
            if noise_path.endswith(".npz"):
                clean_path = _clean_from_npz(noise_path)
            else:
                base = os.path.basename(noise_path)
                if ".csv_" in base:
                    prefix = base.split(".csv_", 1)[0]
                    clean_name = prefix + ".csv_clean.gz"
                else:
                    prefix = base.replace(".gz", "")
                    clean_name = prefix + "_clean.gz"
                clean_path = os.path.join(clean_dir, clean_name)

                if not os.path.isfile(clean_path):
                    if os.path.basename(clean_path) in clean_basenames:
                        clean_path = os.path.join(clean_dir, os.path.basename(clean_path))

            if not clean_path or (not os.path.isfile(clean_path)):
                continue

            rows.append({"ber": str(ber), "noise_path": str(noise_path), "clean_path": str(clean_path)})
            kept += 1

        if strict_k and kept < k_per_ber:
            example = cand[0]
            raise RuntimeError(
                f"BER{ber}: only paired {kept}/{k_per_ber} items.\n"
                f"Example noise: {example}\n"
                f"Hint: for NPZ, ensure source_clean_csv exists in the npz OR the clean basename exists in clean_dir."
            )
        if kept == 0:
            example = cand[0]
            raise RuntimeError(
                f"Found noise files for BER{ber} but none paired to clean in {clean_dir}.\n"
                f"Example noise: {example}\n"
                f"Hint: for NPZ, ensure source_clean_csv exists in the npz OR the clean basename exists in clean_dir."
            )

    ensure_dirs(os.path.dirname(out_csv))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ber", "noise_path", "clean_path"])
        w.writeheader()
        w.writerows(rows)

    return rows


def _select_one_file_per_ber_for_plots(eval_rows: List[Dict[str, str]], bers: List[int], seed: int) -> Dict[int, str]:
    """
    Select one NPZ file per BER for consistent plot generation across all variants.
    Returns dict: BER -> noise_path (NPZ)
    """
    rng = random.Random(int(seed))
    _ = rng  # deterministic placeholder; selection is stable via first item

    ber_files: Dict[int, str] = {}
    for ber in bers:
        candidates = [r for r in eval_rows if int(r.get("ber", -1)) == ber and r.get("noise_path", "").endswith(".npz")]
        if not candidates:
            print(f"[WARN] No NPZ files found for BER{ber} in eval manifest")
            continue
        selected = candidates[0]
        ber_files[ber] = selected["noise_path"]
        print(f"[INFO] Selected for BER{ber} plots: {os.path.basename(selected['noise_path'])}")
    return ber_files


def _metrics_from_eval_per_ber(eval_per_ber_csv: str) -> Dict[str, float]:
    out = {"rmse": np.nan, "rmse_trim5": np.nan, "rmse_q75": np.nan}
    if not os.path.isfile(eval_per_ber_csv):
        return out

    try:
        df = pd.read_csv(eval_per_ber_csv)
        if df is None or df.empty:
            return out

        def _mean_col(cands: List[str]) -> float:
            for c in cands:
                if c in df.columns:
                    v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                    if len(v) > 0:
                        return float(v.mean())
            if any("rmse" in str(c).lower() for c in df.columns):
                cols = [c for c in df.columns if str(c).lower().startswith("rmse")]
                if cols:
                    v = pd.to_numeric(df[cols[0]], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                    if len(v) > 0:
                        return float(v.mean())
            return float("nan")

        out["rmse"] = _mean_col(["mean_rmse", "rmse_model_mean", "rmse_mu_mean", "rmse_mean", "rmse_model", "rmse"])
        out["rmse_trim5"] = _mean_col(["mean_rmse_trim5", "rmse_trim5", "rmse_trim"])
        out["rmse_q75"] = _mean_col(["mean_rmse_q75", "rmse_q75"])
        return out
    except Exception as e:
        print(f"[WARN] Failed parsing {eval_per_ber_csv}: {e}")
        return out


def _read_effective_recon_type(out_dir: str) -> str:
    p = os.path.join(out_dir, "effective_config.json")
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "r") as f:
            cfg = json.load(f)
        loss = cfg.get("loss", {}) or {}
        rt = loss.get("recon_type", "")
        return str(rt) if rt is not None else ""
    except Exception:
        return ""


def _make_balanced_ber_sequence(bers: List[int], epochs: int, seed: int) -> List[int]:
    bers = [int(b) for b in bers]
    epochs = int(epochs)
    if epochs <= 0:
        raise ValueError(f"epochs must be positive; got {epochs}")
    if len(bers) == 0:
        raise ValueError("bers must be non-empty")

    reps = (epochs + len(bers) - 1) // len(bers)
    seq = (bers * reps)[:epochs]
    rng = random.Random(int(seed))
    rng.shuffle(seq)
    return seq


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
        {
            "predict_center": True,
            "predict_window": False,
            "window_out": False,
            "center_only": True,
        }
    )

    ov.setdefault("evaluation", {})
    ov["evaluation"].update(
        {
            "target_mode": "center",
            "predict_center": True,
            "predict_window": False,
            "center_only": True,
            "return_window_targets": False,
        }
    )

    ov["target_mode"] = "center"
    ov["predict_center"] = True
    ov["predict_window"] = False
    ov["window_out"] = False
    ov["center_only"] = True


def _apply_exp1_style_eval_flags(ov: Dict[str, Any], eval_n_per_ber: int) -> None:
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


def _make_ieee32_bitexp_weights(base: float, normalize: str = "mean1") -> List[float]:
    b = float(base)
    if not np.isfinite(b) or b <= 1.0:
        raise ValueError(f"--bit_exp_base must be > 1.0; got {base}")

    w = np.ones((32,), dtype=np.float32)

    for pwr, idx in enumerate(range(31, 8, -1)):
        w[idx] = b ** float(pwr)

    for pwr, idx in enumerate(range(8, 0, -1)):
        w[idx] = b ** float(23 + pwr)

    w[0] = b ** float(31)

    if str(normalize).lower() == "mean1":
        w = w / (float(w.mean()) + 1e-8)

    return w.astype(np.float32).tolist()


def _choose_es_monitor_for_loss_tag(loss_tag: str) -> str:
    t = str(loss_tag).lower()
    if t in ("rmse", "mse"):
        return "val_reconstruction_loss"
    if "bce" in t:
        return "val_loss"
    return "val_loss"


def _force_standard_trainer(ov: Dict[str, Any]) -> None:
    """
    NEW: Force the standard trainer (like exp_test_run).
    This is the key change you requested.
    """
    ov.setdefault("training", {})

    # Force trainer selection
    ov["training"]["trainer"] = "standard"
    ov["training"]["trainer_type"] = "standard"
    ov["training"]["train_loop"] = "standard"
    ov["training"]["mode"] = "standard"

    # Force off alt modes
    ov["training"].pop("round_robin", None)
    ov["training"]["round_robin"] = {"enabled": False}

    ov.pop("hard_mining", None)
    ov["training"]["hard_mining"] = False
    ov["training"]["hard_mining_enabled"] = False
    ov["training"]["use_hard_mining"] = False


def _build_override_dict(
    *,
    run_name: str,
    out_root_abs: str,
    out_dir_abs: str,
    clean_dir_abs_dataset_root: str,
    noise_dir_abs: str,
    seed: int,
    epochs: int,
    ber_limit: int,
    bers: List[int],
    eval_manifest_path: str,
    eval_n_files: int,
    eval_n_per_ber: int,
    loss_cfg: dict,
    batch_size: Optional[int],
    max_train_windows: Optional[int],
    early_stop_enabled: bool,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_restore_best: bool,
    lr_plateau_enabled: bool,
    lr_plateau_patience: int,
    lr_plateau_factor: float,
    lr_plateau_min_lr: float,
) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)
    ov["ber_limit"] = int(ber_limit)

    ov["loss"] = copy.deepcopy(loss_cfg) if isinstance(loss_cfg, dict) else {}

    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs_dataset_root),
        "noise_dir": str(noise_dir_abs),
    }
    ov["output_dir"] = str(out_dir_abs)
    ov["clean_dir"] = str(clean_dir_abs_dataset_root)
    ov["noise_dir"] = str(noise_dir_abs)

    ov["data"] = {
        "clean_dir": str(clean_dir_abs_dataset_root),
        "noise_dir": str(noise_dir_abs),
        "train_noise_dir": str(noise_dir_abs),
    }
    ov["train_noise_dir"] = str(noise_dir_abs)

    ov["discovery"] = {"mode": "npz"}

    ov["train_curriculum"] = {"enabled": False, "per_epoch": False}
    ov["curriculum"] = {"enabled": False, "per_epoch": False}

    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "balance_ber": True,
        "train_bers": [int(b) for b in bers],
        "mode": "standard",
    }
    if batch_size is not None:
        tr["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)
    ov["training"] = tr

    if batch_size is not None:
        ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)
    ov["epochs"] = int(epochs)

    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    ov["eval_manifest"] = str(eval_manifest_path)
    ov["eval_manifest_path"] = str(eval_manifest_path)
    ov["eval_pairs_csv"] = str(eval_manifest_path)
    ov["eval_n_files"] = int(eval_n_files)

    _apply_exp1_style_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))
    _apply_center_only_task_semantics(ov)

    # Early stop / LR plateau monitor selection
    monitor = _choose_es_monitor_for_loss_tag(loss_tag=str(run_name).split("_", 2)[1] if "_" in run_name else "")

    ov["early_stop"] = {
        "enabled": bool(early_stop_enabled),
        "monitor": str(monitor),
        "mode": "min",
        "patience": int(early_stop_patience),
        "min_delta": float(early_stop_min_delta),
        "restore_best_weights": bool(early_stop_restore_best),
    }

    ov["lr_plateau"] = {
        "enabled": bool(lr_plateau_enabled),
        "monitor": str(monitor),
        "mode": "min",
        "patience": int(lr_plateau_patience),
        "factor": float(lr_plateau_factor),
        "min_lr": float(lr_plateau_min_lr),
    }

    # NEW: force standard trainer always
    _force_standard_trainer(ov)

    return ov


def _clear_screen() -> None:
    try:
        if sys.stdout.isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
    except Exception:
        pass


def _run_one_with_exp_runner(
    *,
    runner_py: str,
    yaml_config: str,
    run_name: str,
    override_path: str,
    out_dir_abs: str,
    epochs: int,
    batch_size: Optional[int],
    max_train_windows: Optional[int],
    eval_n_per_ber: int,
    early_stop_monitor: str,
    clear_every_s: int = 120,
    tail_lines: int = 80,
    extra_env: Optional[Dict[str, str]] = None,
) -> int:
    """
    NOTE: We intentionally do NOT pass --hard_mining or any rr flags here.
    The override forces standard trainer.
    """
    cmd = [
        sys.executable,
        "-u",
        runner_py,
        "--config",
        yaml_config,
        "--config_override",
        override_path,
        "--run_name",
        run_name,
        "--epochs",
        str(int(epochs)),
        "--eval_n_per_ber",
        str(int(eval_n_per_ber)),
        "--early_stop_monitor",
        str(early_stop_monitor),
    ]

    if batch_size is not None:
        cmd += ["--batch_size", str(int(batch_size))]
    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})

    ensure_dirs(out_dir_abs)
    log_path = os.path.join(out_dir_abs, "runner_stdout.log")

    print(f"[CMD] {' '.join(cmd)}")
    print(f"[INFO] Streaming runner output -> {log_path}")
    sys.stdout.flush()

    tail = deque(maxlen=max(1, int(tail_lines)))
    t0 = time.time()
    last_refresh = 0.0

    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )

        assert p.stdout is not None

        def _refresh(rc: Optional[int]) -> None:
            if not sys.stdout.isatty():
                return
            if int(clear_every_s) <= 0:
                return
            _clear_screen()
            elapsed = time.time() - t0
            print(f"[RUN] {run_name}")
            print(f"[INFO] pid={p.pid} elapsed_min={elapsed/60.0:.1f} return_code={(rc if rc is not None else '<running>')}")
            print(f"[LOG] {log_path}")
            print("-" * 70)
            if len(tail) == 0:
                print("<no output yet>")
            else:
                for ln in list(tail):
                    sys.stdout.write(ln)
            print("-" * 70)
            sys.stdout.flush()

        _refresh(None)

        while True:
            line = p.stdout.readline()
            if line:
                lf.write(line)
                lf.flush()
                tail.append(line)

            rc = p.poll()
            now = time.time()

            if sys.stdout.isatty() and int(clear_every_s) > 0:
                if (now - last_refresh) >= float(clear_every_s):
                    last_refresh = now
                    _refresh(rc)

            if rc is not None:
                rest = p.stdout.read()
                if rest:
                    for ln in rest.splitlines(True):
                        lf.write(ln)
                        tail.append(ln)
                    lf.flush()
                break

        _refresh(p.returncode)
        return int(p.returncode)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True, help="Path to CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)")
    ap.add_argument("--runner", default=os.path.join("experiments", "exp_runner.py"))
    ap.add_argument("--out_root", default=os.path.join("results", "exp0_loss"), help="Output root")

    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed_base", type=int, default=1337)

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)

    ap.add_argument("--bers", type=str, default="10,20,30,40")
    ap.add_argument("--ber_limit", type=int, default=40)

    ap.add_argument("--eval_manifest", type=str, default="")
    ap.add_argument("--eval_k_per_ber", type=int, default=5)
    ap.add_argument("--eval_seed", type=int, default=2026)
    ap.add_argument("--regen_eval_manifest", action="store_true")
    ap.add_argument("--eval_manifest_strict_k", action="store_true")
    ap.add_argument("--eval_n_per_ber", type=int, default=100)

    ap.add_argument("--bit_exp_base", type=float, default=1.10)
    ap.add_argument("--no_bitexp", action="store_true")

    # Early stopping
    ap.add_argument("--early_stop", action="store_true")
    ap.add_argument("--early_stop_patience", type=int, default=10)
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0)
    ap.add_argument("--early_stop_restore_best", action="store_true")

    # LR plateau
    ap.add_argument("--lr_plateau", action="store_true")
    ap.add_argument("--lr_plateau_patience", type=int, default=5)
    ap.add_argument("--lr_plateau_factor", type=float, default=0.5)
    ap.add_argument("--lr_plateau_min_lr", type=float, default=1e-6)

    # Bit plots
    ap.add_argument("--generate_plots", action="store_true", help="Generate bit plots after each run")
    ap.add_argument("--plot_batch_size", type=int, default=32, help="Batch size for plot inference")
    ap.add_argument("--plot_stride", type=int, default=1, help="Stride for plot inference")
    ap.add_argument("--plot_max_rows", type=int, default=600, help="Max rows to process for plots")

    # NEW: SavedModel export
    ap.add_argument("--save_models", action="store_true", help="Export reloadable SavedModel for each run")
    ap.add_argument("--skip_reload_check", action="store_true", help="Skip SavedModel reload check (faster)")

    ap.add_argument("--clear_every_s", type=int, default=120)
    ap.add_argument("--tail_lines", type=int, default=80)

    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    cfg_path = os.path.abspath(args.config)
    runner_py = os.path.abspath(args.runner)
    out_root = os.path.abspath(args.out_root)
    ensure_dirs(out_root)

    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"--config not found: {cfg_path}")
    if not os.path.isfile(runner_py):
        raise FileNotFoundError(f"--runner not found: {runner_py}")

    base_dir = os.path.dirname(cfg_path)
    cfg = load_yaml(cfg_path)

    base_yaml = os.path.join(base_dir, "base.yaml")
    if os.path.isfile(base_yaml):
        cfg = deep_update(load_yaml(base_yaml), cfg)

    cfg["model_type"] = "cnn"

    bers = [int(x.strip()) for x in args.bers.split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --bers '{args.bers}'")

    cfg_training = cfg.get("training", {}) or {}
    default_batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else int(cfg_training.get("batch_size", cfg.get("batch_size", 32)))
    )
    default_max_train_windows = (
        int(args.max_train_windows)
        if args.max_train_windows is not None
        else int(cfg_training.get("max_train_windows", cfg.get("max_train_windows", 256)))
        if (cfg_training.get("max_train_windows", cfg.get("max_train_windows", 256))) is not None
        else None
    )

    clean_dir_dataset_root_abs, noise_dir_abs = _forced_dirs_abs_or_fallback(cfg)
    clean_dir_for_manifest = _canonical_clean_dir(clean_dir_dataset_root_abs)
    clean_dir_dataset_root_abs = _dataset_root_from_clean_dir(clean_dir_dataset_root_abs)

    print(f"[INFO] FORCED clean_dir (dataset root): {clean_dir_dataset_root_abs}")
    print(f"[INFO] FORCED noise_dir: {noise_dir_abs}")
    print(f"[INFO] Manifest clean_dir (pairing): {clean_dir_for_manifest}")
    print(f"[INFO] TRAINER FORCED: standard")
    print(f"[INFO] Generate plots: {args.generate_plots}")
    print(f"[INFO] Save models: {args.save_models}")

    if args.eval_manifest:
        eval_manifest_path = os.path.abspath(args.eval_manifest)
        if not os.path.isfile(eval_manifest_path):
            raise FileNotFoundError(f"--eval_manifest not found: {eval_manifest_path}")
        eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")
    else:
        eval_manifest_path = os.path.join(out_root, "eval_manifest.csv")
        if args.regen_eval_manifest or (not os.path.isfile(eval_manifest_path)):
            eval_rows = _build_fixed_eval_manifest(
                clean_dir=clean_dir_for_manifest,
                noise_dir=noise_dir_abs,
                bers=bers,
                k_per_ber=args.eval_k_per_ber,
                seed=args.eval_seed,
                out_csv=eval_manifest_path,
                strict_k=bool(args.eval_manifest_strict_k),
            )
        else:
            eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")

    eval_n = int(len(eval_rows))
    if eval_n <= 0:
        raise RuntimeError(f"Eval manifest is empty: {eval_manifest_path}")

    print(f"[INFO] Fixed eval manifest: {eval_manifest_path} (n={eval_n}, k_per_ber={args.eval_k_per_ber})")

    ber_files_for_plots = _select_one_file_per_ber_for_plots(eval_rows, bers, args.eval_seed)
    if args.generate_plots:
        print(f"[INFO] Will generate plots for {len(ber_files_for_plots)} BERs using shared files")

    base_ieee_weights = {
        "sign": 6.0,
        "exp_msb": 10.0,
        "exp_lsb": 6.0,
        "mant_msb": 2.0,
        "mant_lsb": 1.0,
    }

    loss_variants: List[Tuple[str, Dict[str, Any]]] = [
        ("rmse", {"recon_type": "mse"}),
        ("bce", {"recon_type": "bce"}),
        (
            "bce_ieee_weighted",
            {
                "recon_type": "bce_ieee_weighted",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
            },
        ),
    ]

    if not bool(args.no_bitexp):
        bitexp_w = _make_ieee32_bitexp_weights(base=float(args.bit_exp_base), normalize="mean1")
        loss_variants.append(
            (
                "bce_ieee_bitexp",
                {
                    "recon_type": "bce_ieee_bitexp",
                    "ieee_weighted_scope": "all",
                    "ieee_bit_weights_32": bitexp_w,
                    "bit_exp_base": float(args.bit_exp_base),
                    "bit_exp_normalize": "mean1",
                },
            )
        )

    rows: List[Dict[str, Any]] = []
    loss_tracking: Dict[str, List[str]] = {}

    for tag, loss_cfg in loss_variants:
        for r in range(int(args.repeats)):
            seed = int(args.seed_base + r)
            run_name = f"cnn_{tag}_seed{seed}"
            out_dir_abs = os.path.abspath(os.path.join(out_root, run_name))
            ensure_dirs(out_dir_abs)

            monitor = _choose_es_monitor_for_loss_tag(tag)

            override = _build_override_dict(
                run_name=run_name,
                out_root_abs=os.path.abspath(out_root),
                out_dir_abs=out_dir_abs,
                clean_dir_abs_dataset_root=clean_dir_dataset_root_abs,
                noise_dir_abs=noise_dir_abs,
                seed=seed,
                epochs=int(args.epochs),
                ber_limit=int(args.ber_limit),
                bers=bers,
                eval_manifest_path=os.path.abspath(eval_manifest_path),
                eval_n_files=eval_n,
                eval_n_per_ber=int(args.eval_n_per_ber),
                loss_cfg=loss_cfg,
                batch_size=int(default_batch_size) if default_batch_size is not None else None,
                max_train_windows=int(default_max_train_windows) if default_max_train_windows is not None else None,
                early_stop_enabled=bool(args.early_stop),
                early_stop_patience=int(args.early_stop_patience),
                early_stop_min_delta=float(args.early_stop_min_delta),
                early_stop_restore_best=bool(args.early_stop_restore_best),
                lr_plateau_enabled=bool(args.lr_plateau),
                lr_plateau_patience=int(args.lr_plateau_patience),
                lr_plateau_factor=float(args.lr_plateau_factor),
                lr_plateau_min_lr=float(args.lr_plateau_min_lr),
            )

            override_path = os.path.join(out_dir_abs, "config_override.json")
            with open(override_path, "w") as f:
                json.dump(override, f, indent=2, sort_keys=True)

            print(f"\n{'='*70}")
            print(f"[RUN] {run_name}")
            print(f"[INFO] out_dir={out_dir_abs}")
            print(f"[INFO] max_epochs={args.epochs} ber_limit={args.ber_limit} eval_n_per_ber={args.eval_n_per_ber}")
            print(f"[INFO] training.batch_size={default_batch_size} training.max_train_windows={default_max_train_windows}")
            print(f"[INFO] TRAINER FORCED: standard")
            print(f"[INFO] early_stop={bool(args.early_stop)} monitor={monitor} patience={args.early_stop_patience}")
            print(f"[INFO] lr_plateau={bool(args.lr_plateau)}")
            print(f"[INFO] loss_cfg={loss_cfg}")
            print(f"[INFO] terminal_refresh: clear_every_s={args.clear_every_s} tail_lines={args.tail_lines}")
            print(f"{'='*70}")

            rc = 0
            if args.dry_run:
                print("[DRY RUN] Skipping execution.")
            else:
                rc = _run_one_with_exp_runner(
                    runner_py=runner_py,
                    yaml_config=cfg_path,
                    run_name=run_name,
                    override_path=override_path,
                    out_dir_abs=out_dir_abs,
                    epochs=int(args.epochs),
                    batch_size=int(default_batch_size) if default_batch_size is not None else None,
                    max_train_windows=int(default_max_train_windows) if default_max_train_windows is not None else None,
                    eval_n_per_ber=int(args.eval_n_per_ber),
                    early_stop_monitor=str(monitor),
                    clear_every_s=int(args.clear_every_s),
                    tail_lines=int(args.tail_lines),
                )

            # Export reloadable SavedModel (NEW)
            saved_model_dir = ""
            if (not args.dry_run) and rc == 0 and bool(args.save_models):
                try:
                    # If you truly want to skip reload test for speed, we still export
                    if bool(args.skip_reload_check):
                        # Export without reload test by calling save directly
                        _m, _T, cfg2 = _load_model_with_weights(out_dir_abs)
                        saved_dir = os.path.join(out_dir_abs, "saved_model")
                        ensure_dirs(saved_dir)
                        try:
                            _m.save(saved_dir, include_optimizer=False)
                        except TypeError:
                            _m.save(saved_dir)
                        man = {
                            "saved_model_dir": saved_dir,
                            "weights_source": _find_best_weights(out_dir_abs),
                            "window_T": int(_T),
                            "input_shape": cfg2.get("input_shape"),
                            "effective_config": os.path.join(out_dir_abs, "effective_config.json"),
                            "exported_at": datetime.now().isoformat(timespec="seconds"),
                            "reload_check": False,
                        }
                        with open(os.path.join(out_dir_abs, "saved_model_manifest.json"), "w") as f:
                            json.dump(man, f, indent=2, sort_keys=True)
                        saved_model_dir = saved_dir
                        print(f"[MODEL] SavedModel exported (reload check skipped): {saved_dir}")
                    else:
                        saved_model_dir = _export_saved_model(out_dir_abs) or ""
                except Exception as e:
                    print(f"[ERROR] SavedModel export failed: {e}")
                    import traceback
                    traceback.print_exc()

            # Generate bit plots if requested
            plot_paths = {}
            if args.generate_plots and rc == 0 and ber_files_for_plots:
                try:
                    plot_paths = _generate_bit_plots_for_run(
                        run_dir=out_dir_abs,
                        ber_files=ber_files_for_plots,
                        batch_size=args.plot_batch_size,
                        stride=args.plot_stride,
                        max_rows=args.plot_max_rows,
                    )
                except Exception as e:
                    print(f"[ERROR] Plot generation failed: {e}")
                    import traceback
                    traceback.print_exc()

            active_type = _read_effective_recon_type(out_dir_abs)
            loss_tracking.setdefault(tag, []).append(active_type or "")

            eval_per_ber_csv = os.path.join(out_dir_abs, "eval_per_ber.csv")
            mets = _metrics_from_eval_per_ber(eval_per_ber_csv)

            row: Dict[str, Any] = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "loss_tag": tag,
                "variant": run_name,
                "recon_type": str(loss_cfg.get("recon_type", "")),
                "active_recon_type": str(active_type or ""),
                "max_epochs": int(args.epochs),
                "seed": seed,
                "bers": ",".join(str(b) for b in bers),
                "ber_limit": int(args.ber_limit),
                "eval_manifest": os.path.abspath(eval_manifest_path),
                "eval_n_files_manifest": eval_n,
                "eval_n_per_ber": int(args.eval_n_per_ber),
                "trainer_forced": "standard",
                "training_batch_size": int(default_batch_size) if default_batch_size is not None else np.nan,
                "training_max_train_windows": int(default_max_train_windows) if default_max_train_windows is not None else np.nan,
                "early_stop_enabled": bool(args.early_stop),
                "early_stop_monitor": str(monitor),
                "early_stop_patience": int(args.early_stop_patience),
                "lr_plateau_enabled": bool(args.lr_plateau),
                "return_code": int(rc),
                "rmse_single": float(mets["rmse"]) if np.isfinite(mets["rmse"]) else np.nan,
                "rmse_trim5_single": float(mets["rmse_trim5"]) if np.isfinite(mets["rmse_trim5"]) else np.nan,
                "rmse_q75_single": float(mets["rmse_q75"]) if np.isfinite(mets["rmse_q75"]) else np.nan,
                "rmse_is_finite": bool(np.isfinite(mets["rmse"])),
                "out_dir": out_dir_abs,
                "runner_log": os.path.join(out_dir_abs, "runner_stdout.log"),
                "plots_generated": len(plot_paths) if plot_paths else 0,
                "plot_bers": ",".join(str(b) for b in sorted(plot_paths.keys())) if plot_paths else "",
                "saved_model_dir": saved_model_dir,
            }

            for k in ["ieee_weighted_scope", "ieee_field_weights", "ieee_bit_weights_32", "bit_exp_base", "bit_exp_normalize"]:
                if k in loss_cfg:
                    row[k] = loss_cfg[k]

            rows.append(row)
            pd.DataFrame([row]).to_csv(os.path.join(out_dir_abs, "exp0_eval.csv"), index=False)

    df = pd.DataFrame(rows)
    for c in ("rmse_single", "rmse_trim5_single", "rmse_q75_single"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    summary_path = os.path.join(out_root, "loss_sweep_summary.csv")
    if os.path.isfile(summary_path):
        try:
            df_prev = pd.read_csv(summary_path)
            df = pd.concat([df_prev, df], ignore_index=True)
        except Exception:
            pass
    df.to_csv(summary_path, index=False)
    print(f"\n[LOGGED] {summary_path}")

    rmse_stats = (
        df.groupby("loss_tag")["rmse_single"]
        .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
        .reset_index()
        .sort_values("mean")
    )

    stats_path = os.path.join(out_root, "loss_sweep_stats.csv")
    rmse_stats.to_csv(stats_path, index=False)
    print("\n[STATS] RMSE (grouped by loss_tag)")
    print(rmse_stats)
    print(f"[LOGGED] {stats_path}")

    if args.generate_plots:
        print(f"\n[INFO] Bit plots saved in <run_dir>/bitplots/ for each variant")
    if args.save_models:
        print(f"[INFO] SavedModels saved in <run_dir>/saved_model/ for each variant")


if __name__ == "__main__":
    main()
