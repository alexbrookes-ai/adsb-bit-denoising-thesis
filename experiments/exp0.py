#!/usr/bin/env python3
"""
experiments/exp0.py
----------------------------------------------------------------------
Experiment 0: Loss sweep runner (UPDATED to use exp_runner.py)

Key changes vs older exp0.py:
- Uses experiments/exp_runner.py as a subprocess per run (process isolation)
  -> prevents "label-only" sweeps due to stale module globals / tf.function traces
- Sweeps recon losses by writing a per-run JSON config override
- Forces identical evaluation across runs via a fixed eval manifest CSV
- Disables curriculum and disables early stopping / LR plateau
- Optionally computes Brier score from runner-exported eval_bits.npz

CRITICAL FIXES (2026-01-21):
- Forces PathManager output under <out_root> by writing:
    override["paths"]["out_root"] = <out_root>
    override["paths"]["output_dir"] = <out_root>/<run_name>
    override["output_dir"] = <out_root>/<run_name>
- Forces FileDiscovery to find noise/clean files regardless of subprocess cwd by
  writing ABSOLUTE:
    override["paths"]["clean_dir"], override["paths"]["noise_dir"]
    override["clean_dir"], override["noise_dir"], override["data"]["..."]
- Runs exp_runner.py with cwd=REPO_ROOT so any remaining relative paths
  resolve correctly.

NEW (2026-01-21, match exp1_run_aoa_aoo evaluation semantics):
- Forces NPZ dirs exactly like exp1_run_aoa_aoo.py:
    clean_dir = data/datasets/lla_u32_v1   (dataset ROOT, not clean_csv)
    noise_dir = data/Train_Validation
  (Uses absolute paths in overrides for robustness.)
- Forces stratified evaluation flags (new + legacy):
    evaluation.use_stratified = True
    eval_use_stratified = True
- Forces window-in -> center-out target semantics (32xN in, 32x1 out),
  so evaluator never sees Y with shape [N, RF, 32].

CRITICAL FIX (2026-01-21, stats bug):
- eval_per_ber.csv produced by Evaluator uses columns like:
    ber, mean_rmse, std_rmse, n, ...
  The previous _rmse_from_eval_per_ber() only looked for rmse_model_mean/etc,
  resulting in all-NaN rmse_single and thus n=0 in loss_sweep_stats.csv.
  This drop-in now robustly reads mean_rmse first (then other legacy columns).

NEW (2026-01-21, manifest robustness):
- When building eval manifest, we now keep scanning candidates until we collect
  k_per_ber *paired* items per BER (instead of only checking the first k).

NEW (2026-01-21, optional new loss variant):
- Adds "bce_ieee_bitexp_weighted" variant: per-bit exponential weights
  by IEEE significance (sign > exponent > mantissa, MSB > LSB).
  NOTE: this requires training/losses.py to recognize recon_type and to read
  loss["ieee_bit_weights_32"]. If not implemented yet, exp0's verification
  will flag mismatches (active_recon_type).

CRITICAL FIX (2026-01-21, ROUND ROBIN):
- Previous exp0.py mistakenly wrote:
    training.round_robin.enabled = false
  which forced exp_runner into mode=standard.
- This drop-in now forces round robin ON by default by writing:
    training.round_robin.enabled = true
    training.mode = "round_robin"        (belt-and-suspenders)
    training.train_bers = [10,20,30,40]  (explicit for RR trainer)
  You can disable RR via --no_round_robin if you need to debug.

Also:
- Ensures training.batch_size / training.max_train_windows are written into the
  override (runner logs and behavior were showing it reads these from training.*).

Output structure:
  <out_root>/
    eval_manifest.csv
    cnn_<loss>_seed<seed>/
      config_override.json
      effective_config.json
      eval_per_ber.csv
      eval_per_file.csv
      eval_bits.npz               (if --eval_brier enabled; via --eval_save_bits_npz)
      exp0_eval.csv
    loss_sweep_summary.csv
    loss_sweep_stats.csv
    loss_sweep_brier_stats.csv

DROP-IN (updated 2026-01-21)
----------------------------------------------------------------------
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
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

# ----------------------------------------------------------------------
# Repo path MUST be set before importing repo modules
# ----------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

# We still reuse YAML utilities from exp1_run (safe & stable helpers)
from experiments.exp1_run import load_yaml, deep_update, ensure_dirs

# ----------------------------------------------------------------------
# Match exp1_run_aoa_aoo forced NPZ dirs (but use ABSOLUTE in overrides)
# ----------------------------------------------------------------------
FORCED_CLEAN_DIR_REL = os.path.join("data", "datasets", "lla_u32_v1")   # dataset root
FORCED_NOISE_DIR_REL = os.path.join("data", "Train_Validation")


def _forced_dirs_abs_or_fallback(cfg: dict) -> Tuple[str, str]:
    """
    Match exp1_run_aoa_aoo.py: force NPZ dirs if they exist under repo root.
    Otherwise fall back to config inference.
    Returns (clean_dir_abs, noise_dir_abs).
    """
    forced_clean = os.path.abspath(os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL))
    forced_noise = os.path.abspath(os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL))
    if os.path.isdir(forced_clean) and os.path.isdir(forced_noise):
        return forced_clean, forced_noise
    # fallback (older behavior)
    return _guess_dirs_from_cfg(cfg)


# ----------------------------------------------------------------------
# Small path helpers
# ----------------------------------------------------------------------
def _canonical_clean_dir(clean_dir: str) -> str:
    """
    Allow clean_dir to be:
      - data/datasets/lla_u32_v1              (dataset root)
      - data/datasets/lla_u32_v1/clean_csv    (canonical)
      - legacy clean folder
    If dataset root is provided and clean_csv exists, use it.
    """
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
    """
    If clean_dir points at .../clean_csv, return its parent dataset root.
    Otherwise return clean_dir unchanged.
    """
    if not clean_dir:
        return clean_dir
    cd = os.path.abspath(clean_dir)
    if os.path.basename(os.path.normpath(cd)) == "clean_csv":
        return os.path.abspath(os.path.join(cd, ".."))
    return cd


def _guess_dirs_from_cfg(cfg: dict) -> Tuple[str, str]:
    """
    Infer clean/noise dirs from YAML config, with u32-dataset defaults.
    Returns (clean_dir_abs, noise_dir_abs).
    """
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

    # NOTE: for manifest pairing we want clean_csv when dataset root is provided
    clean_dir = _canonical_clean_dir(clean_dir)
    clean_dir = os.path.abspath(clean_dir)
    noise_dir = os.path.abspath(noise_dir)
    return clean_dir, noise_dir


# ----------------------------------------------------------------------
# Fixed eval manifest generation
# ----------------------------------------------------------------------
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
    Create a fixed eval manifest so every trained model is evaluated identically.
    Supports BOTH:
      - legacy noise: *.csv.gz / *.gz / *.csv
      - new u32 noise: *.npz (preferred)
    Output CSV columns: ber,noise_path,clean_path

    strict_k:
      - False: require at least 1 paired example per BER
      - True: require >= k_per_ber paired examples per BER
    """
    import numpy as _np

    bers = [int(b) for b in bers]
    k_per_ber = int(k_per_ber)
    if k_per_ber <= 0:
        raise ValueError(f"k_per_ber must be positive; got {k_per_ber}")

    # For pairing, we want clean_csv if dataset root was provided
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

        # If relative, interpret relative to repo root (not cwd).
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

        # Prefer NPZ candidates
        for root, _, files in os.walk(noise_dir):
            for f in files:
                if f.endswith(".npz") and (f"BER{ber}" in f or f"BER{ber:02d}" in f):
                    cand.append(os.path.join(root, f))

        # Legacy candidates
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


# ----------------------------------------------------------------------
# Metrics (RMSE + Brier from saved eval cache)
# ----------------------------------------------------------------------
def _brier_from_probs(y_true_bits: np.ndarray, y_pred_probs: np.ndarray) -> float:
    """
    Mean Brier score over all elements: mean((p - y)^2).
    Handles shapes:
      - (B, 32)
      - (B, T, 32)  -> uses center timestep by default
    """
    if y_true_bits is None or y_pred_probs is None:
        return np.nan

    yt = np.asarray(y_true_bits, dtype=np.float32)
    yp = np.asarray(y_pred_probs, dtype=np.float32)

    if yt.ndim == 3:
        yt = yt[:, yt.shape[1] // 2, :]
    if yp.ndim == 3:
        yp = yp[:, yp.shape[1] // 2, :]

    try:
        diff = yp - yt
        return float(np.mean(diff * diff))
    except Exception:
        return np.nan


def _brier_from_saved_eval_cache(out_dir: str) -> Optional[float]:
    """
    Compute Brier from saved eval tensors (preferred).
    Supported files (best-effort):
      - eval_bits.npz with keys: y_true_bits, y_pred_probs
      - eval_cache.npz with keys: y_true, y_pred
      - eval_preds.npz with similar keys
    """
    for fn in ["eval_bits.npz", "eval_cache.npz", "eval_preds.npz"]:
        p = os.path.join(out_dir, fn)
        if not os.path.isfile(p):
            continue
        try:
            z = np.load(p, allow_pickle=True)
            keys = set(z.files)

            y_true = None
            y_pred = None

            for k in ["y_true_bits", "y_true", "Y_true", "true_bits", "clean_bits", "targets_bits"]:
                if k in keys:
                    y_true = z[k]
                    break

            for k in ["y_pred_probs", "y_pred", "Y_pred", "pred_probs", "probs", "predictions_probs"]:
                if k in keys:
                    y_pred = z[k]
                    break

            if y_true is None or y_pred is None:
                continue

            return _brier_from_probs(y_true, y_pred)
        except Exception as e:
            print(f"[WARN] Failed reading {p}: {e}")
            continue

    return None


def _rmse_from_eval_per_ber(eval_per_ber_csv: str) -> float:
    """
    Robustly compute a single scalar RMSE for this run from eval_per_ber.csv.

    Preferred schema (current Evaluator):
      - ber, mean_rmse, std_rmse, n, min, max, ...
    Legacy / alternate schemas:
      - rmse_model_mean, rmse_mu_mean, rmse_mean, rmse, ...

    This returns the mean across available BER rows (equal-weighted).
    """
    if not os.path.isfile(eval_per_ber_csv):
        return np.nan

    try:
        df = pd.read_csv(eval_per_ber_csv)
        if df is None or df.empty:
            return np.nan

        candidate_cols = [
            "mean_rmse",         # <-- current Evaluator output
            "rmse_model_mean",
            "rmse_mu_mean",
            "rmse_mean",
            "rmse_model",
            "rmse",
        ]

        rmse_col = None
        for c in candidate_cols:
            if c in df.columns:
                rmse_col = c
                break

        if rmse_col is None:
            rmse_cols = [c for c in df.columns if str(c).lower().startswith("rmse")]
            if rmse_cols:
                rmse_col = rmse_cols[0]

        if rmse_col is None:
            return np.nan

        v = pd.to_numeric(df[rmse_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(v) == 0:
            return np.nan

        return float(v.mean())
    except Exception as e:
        print(f"[WARN] Failed parsing {eval_per_ber_csv}: {e}")
        return np.nan


def _read_effective_recon_type(out_dir: str) -> str:
    """
    Read recon_type from effective_config.json if present.
    """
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


# ----------------------------------------------------------------------
# Override construction (disable curriculum + ES/LR plateau)
# ----------------------------------------------------------------------
def _make_balanced_ber_sequence(bers: List[int], epochs: int, seed: int) -> List[int]:
    """
    Return a length=epochs list where each BER is represented equally (as equally as possible),
    then shuffled deterministically by seed.
    """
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
    """
    Force "window-in -> center-out" semantics across different historical config keys.

    Goal:
      X: [N, T, ...] (window)
      Y: [N, 32]     (center only)
    """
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
    """
    Match exp1_run_aoa_aoo override behavior:
      evaluation.n_per_ber
      evaluation.use_stratified = True
      eval_use_stratified = True
    """
    ov.setdefault("evaluation", {})
    if isinstance(ov["evaluation"], dict):
        ov["evaluation"]["n_per_ber"] = int(eval_n_per_ber)
        ov["evaluation"]["use_stratified"] = True
    ov["eval_use_stratified"] = True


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
    round_robin_enabled: bool,
    disable_lr_plateau: bool = True,
) -> Dict[str, Any]:
    """
    JSON override consumed by ConfigManager(config_override).

    IMPORTANT:
    - Match exp1_run_aoa_aoo forced data dirs (dataset ROOT for clean_dir).
    - Force stratified eval flags.
    - Force center-only targets.
    - Force RR on (unless --no_round_robin).
    """
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)
    ov["ber_limit"] = int(ber_limit)

    ov["loss"] = copy.deepcopy(loss_cfg) if isinstance(loss_cfg, dict) else {}

    # ---- Paths: FORCE under exp0 out_root and ABSOLUTE data dirs ----
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        # Match exp1 wrapper: clean_dir is dataset root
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

    # Hard-disable curriculum (match exp1 wrapper intent)
    ov["train_curriculum"] = {"enabled": False, "per_epoch": False}
    ov["curriculum"] = {"enabled": False, "per_epoch": False}

    # Training controls (exp0 keeps fixed-cap training)
    # IMPORTANT: exp_runner logs show it reads batch_size/max_train_windows from training.*
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "balance_ber": True,
        "train_bers": [int(b) for b in bers],
        # Belt-and-suspenders: many runners key off training.mode
        "mode": "round_robin" if round_robin_enabled else "standard",
        "round_robin": {
            "enabled": bool(round_robin_enabled),
            # Keep these stable even if base.yaml differs; harmless if unused.
            "yield_named_inputs": True,
            "input_name_x": "x_in",
            "input_name_adj": "adj_in",
        },
    }
    if batch_size is not None:
        tr["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)
    ov["training"] = tr

    # Also mirror common top-level keys for older code paths (harmless)
    if batch_size is not None:
        ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)
    ov["epochs"] = int(epochs)

    ov["early_stop"] = {"enabled": False}
    if disable_lr_plateau:
        ov["lr_plateau"] = {"enabled": False}

    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    # Eval manifest wiring (kept for exp0 consistency)
    ov["eval_manifest"] = str(eval_manifest_path)
    ov["eval_manifest_path"] = str(eval_manifest_path)
    ov["eval_pairs_csv"] = str(eval_manifest_path)
    ov["eval_n_files"] = int(eval_n_files)

    # Match exp1 evaluation flags + n_per_ber meaning
    _apply_exp1_style_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # CRITICAL: ensure window-in -> center-out (32x1) target shapes
    _apply_center_only_task_semantics(ov)

    return ov


def _run_one_with_exp_runner(
    *,
    runner_py: str,
    yaml_config: str,
    run_name: str,
    override_path: str,
    epochs: int,
    batch_size: Optional[int],
    max_train_windows: Optional[int],
    eval_n_per_ber: int,
    eval_save_bits_npz: bool,
    extra_env: Optional[Dict[str, str]] = None,
) -> int:
    """
    Launch exp_runner.py for one run. Returns process return code.
    """
    cmd = [
        sys.executable,
        runner_py,
        "--config",
        yaml_config,
        "--config_override",
        override_path,
        "--run_name",
        run_name,
        "--epochs",
        str(int(epochs)),
        "--no_early_stop",
        "--eval_n_per_ber",
        str(int(eval_n_per_ber)),
    ]

    # NOTE: keep these CLI args as they can override config in exp_runner
    if batch_size is not None:
        cmd += ["--batch_size", str(int(batch_size))]
    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]
    if eval_save_bits_npz:
        cmd += ["--eval_save_bits_npz"]

    env = os.environ.copy()
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})

    print(f"[CMD] {' '.join(cmd)}")
    p = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    return int(p.returncode)


# ----------------------------------------------------------------------
# New: per-bit exponential weights (IEEE-754 layout)
# ----------------------------------------------------------------------
def _make_ieee32_bitexp_weights(base: float, normalize: str = "mean1") -> List[float]:
    """
    Build a 32-length per-bit weight vector assuming IEEE layout:
      idx 0: sign
      idx 1..8: exponent (MSB..LSB)
      idx 9..31: mantissa (MSB..LSB)

    Weights increase exponentially with "significance":
      - sign highest
      - exponent next (MSB>...>LSB)
      - mantissa lowest (MSB>...>LSB)

    normalize:
      - "mean1": scales weights so mean(weights)=1
      - "none": no scaling
    """
    b = float(base)
    if not np.isfinite(b) or b <= 1.0:
        raise ValueError(f"bit_exp_base must be > 1.0; got {base}")

    w = np.ones((32,), dtype=np.float32)

    # Mantissa 23 bits: idx 9..31, MSB at 9, LSB at 31
    # LSB weight b^0 ... MSB weight b^22
    for pwr, idx in enumerate(range(31, 8, -1)):  # 31..9
        w[idx] = b ** float(pwr)

    # Exponent 8 bits: idx 1..8, MSB at 1, LSB at 8
    # LSB weight b^23 ... MSB weight b^30
    for pwr, idx in enumerate(range(8, 0, -1)):  # 8..1
        w[idx] = b ** float(23 + pwr)

    # Sign bit: idx 0 weight b^31
    w[0] = b ** float(31)

    if str(normalize).lower() == "mean1":
        w = w / (float(w.mean()) + 1e-8)

    return w.astype(np.float32).tolist()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True, help="Path to generic CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)")
    ap.add_argument(
        "--runner",
        default=os.path.join("experiments", "exp_runner.py"),
        help="Path to exp_runner.py (default: experiments/exp_runner.py)",
    )
    ap.add_argument("--out_root", default=os.path.join("results", "exp0_loss"), help="Output root")

    ap.add_argument("--repeats", type=int, default=10, help="Independent runs per loss (different seeds)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; actual seed = seed_base + r")

    ap.add_argument("--epochs", type=int, default=30, help="Train for exactly this many epochs (fixed cap).")
    ap.add_argument("--batch_size", type=int, default=None, help="Optional override batch size")
    ap.add_argument("--max_train_windows", type=int, default=None, help="Optional cap for training windows")

    # Round robin controls
    ap.add_argument(
        "--no_round_robin",
        action="store_true",
        help="Disable round-robin training (forces mode=standard). Default: RR enabled.",
    )

    ap.add_argument("--bers", type=str, default="10,20,30,40", help="Comma-separated BERs (for balanced schedule).")
    ap.add_argument("--ber_limit", type=int, default=40, help="Max BER allowed during training file selection.")

    # Eval manifest
    ap.add_argument(
        "--eval_manifest",
        type=str,
        default="",
        help="Optional path to eval manifest CSV (ber,noise_path,clean_path). If empty, auto-generate.",
    )
    ap.add_argument("--eval_k_per_ber", type=int, default=5, help="If generating manifest: trajectories per BER.")
    ap.add_argument("--eval_seed", type=int, default=2026, help="If generating manifest: RNG seed.")
    ap.add_argument("--regen_eval_manifest", action="store_true", help="Regenerate manifest even if it exists.")
    ap.add_argument("--eval_manifest_strict_k", action="store_true", help="Require >=k_per_ber paired per BER.")

    # Eval sampling (windows per BER)
    ap.add_argument(
        "--eval_n_per_ber",
        type=int,
        default=100,
        help="Evaluator stratified sample size per BER (windows).",
    )

    ap.add_argument(
        "--include_soft_value",
        action="store_true",
        help="Also include bce_soft_value in the sweep (legacy float-domain regularizer). Default: off.",
    )

    # New per-bit exponential loss
    ap.add_argument(
        "--bit_exp_base",
        type=float,
        default=1.10,
        help="Base for exponential per-bit weights (must be >1.0). Recommended 1.05..1.20.",
    )
    ap.add_argument(
        "--no_bitexp",
        action="store_true",
        help="Disable the bce_ieee_bitexp_weighted loss variant.",
    )

    # Brier eval controls
    ap.add_argument(
        "--eval_brier",
        action="store_true",
        help="Compute and log Brier score using eval_bits.npz (requires runner export).",
    )
    ap.add_argument("--no_eval_brier", action="store_true", help="Disable Brier eval metric computation.")

    ap.add_argument("--dry_run", action="store_true", help="Print commands but do not execute exp_runner.")
    args = ap.parse_args()

    eval_brier = bool(args.eval_brier) and (not bool(args.no_eval_brier))
    rr_enabled = not bool(args.no_round_robin)

    cfg_path = os.path.abspath(args.config)
    runner_py = os.path.abspath(args.runner)
    out_root = os.path.abspath(args.out_root)
    ensure_dirs(out_root)

    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"--config not found: {cfg_path}")
    if not os.path.isfile(runner_py):
        raise FileNotFoundError(f"--runner not found: {runner_py}")

    # Load YAML (and base.yaml if present)
    base_dir = os.path.dirname(cfg_path)
    cfg = load_yaml(cfg_path)

    base_yaml = os.path.join(base_dir, "base.yaml")
    if os.path.isfile(base_yaml):
        cfg = deep_update(load_yaml(base_yaml), cfg)

    # Force CNN-only (this sweep is about losses, not encoders)
    cfg["model_type"] = "cnn"

    bers = [int(x.strip()) for x in args.bers.split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --bers '{args.bers}'")

    # ----------------------------
    # Determine batch_size / max_train_windows defaults (runner reads training.*)
    # ----------------------------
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

    # ----------------------------
    # Force dirs like exp1_run_aoa_aoo.py
    # ----------------------------
    clean_dir_dataset_root_abs, noise_dir_abs = _forced_dirs_abs_or_fallback(cfg)

    # For manifest pairing we want clean_csv; for overrides we want dataset ROOT
    clean_dir_for_manifest = _canonical_clean_dir(clean_dir_dataset_root_abs)
    clean_dir_dataset_root_abs = _dataset_root_from_clean_dir(clean_dir_dataset_root_abs)

    if not os.path.isdir(clean_dir_dataset_root_abs):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir_dataset_root_abs}")
    if not os.path.isdir(noise_dir_abs):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir_abs}")

    print(f"[INFO] FORCED clean_dir (dataset root): {clean_dir_dataset_root_abs}")
    print(f"[INFO] FORCED noise_dir: {noise_dir_abs}")
    print(f"[INFO] Manifest clean_dir (pairing): {clean_dir_for_manifest}")
    print(f"[INFO] Round-robin enabled: {rr_enabled}")

    # ----------------------------
    # Build / load fixed eval set
    # ----------------------------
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

    # ----------------------------
    # Loss variants (NO YAML duplication)
    # ----------------------------
    base_ieee_weights = {
        "sign": 6.0,
        "exp_msb": 10.0,
        "exp_lsb": 6.0,
        "mant_msb": 2.0,
        "mant_lsb": 1.0,
    }

    loss_variants: List[Tuple[str, Dict[str, Any]]] = [
        ("mse", {"recon_type": "mse"}),
        ("bce", {"recon_type": "bce"}),
        (
            "bce_ieee_weighted",
            {
                "recon_type": "bce_ieee_weighted",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
            },
        ),
        (
            "bce_ieee_weighted_brier",
            {
                "recon_type": "bce_ieee_weighted_brier",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
                "brier_lambda": 0.10,
            },
        ),
        (
            "bce_ieee_weighted_entropy",
            {
                "recon_type": "bce_ieee_weighted_entropy",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
                "entropy_lambda": 0.005,
                "entropy_scope": "all",
            },
        ),
        (
            "bce_ieee_weighted_validfloat",
            {
                "recon_type": "bce_ieee_weighted_validfloat",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
                "validfloat_lambda": 0.02,
                "validfloat_forbid": ["nan", "inf"],
                "validfloat_scope": "center",
            },
        ),
    ]

    # Optional: include soft-value
    if args.include_soft_value:
        loss_variants.append(
            (
                "bce_soft_value",
                {
                    "recon_type": "bce_soft_value",
                    "soft_value_scope": "center",
                    "soft_value_lambda": 0.01,
                    "huber_delta": 0.25,
                    "soft_value_normalize": "divide_by_scale",
                    "soft_value_scale": 90.0,
                    "soft_value_clip_err_abs": 2.0,
                    "soft_value_clip_abs": 90.0,
                    "soft_value_warmup_steps": 200,
                    "soft_value_debug": True,
                    "soft_value_debug_every": 200,
                },
            )
        )

    # New: exponential per-bit significance weights
    if not bool(args.no_bitexp):
        bitexp_w = _make_ieee32_bitexp_weights(base=float(args.bit_exp_base), normalize="mean1")
        loss_variants.append(
            (
                "bce_ieee_bitexp_weighted",
                {
                    "recon_type": "bce_ieee_bitexp_weighted",
                    "ieee_weighted_scope": "all",
                    # NOTE: this key must be supported by training/losses.py to take effect.
                    "ieee_bit_weights_32": bitexp_w,
                    "bit_exp_base": float(args.bit_exp_base),
                    "bit_exp_normalize": "mean1",
                },
            )
        )

    rows: List[Dict[str, Any]] = []
    loss_tracking: Dict[str, List[str]] = {}

    # ----------------------------
    # Sweep (each run uses a fresh exp_runner process)
    # ----------------------------
    for tag, loss_cfg in loss_variants:
        for r in range(int(args.repeats)):
            seed = int(args.seed_base + r)
            run_name = f"cnn_{tag}_seed{seed}"
            out_dir_abs = os.path.abspath(os.path.join(out_root, run_name))
            ensure_dirs(out_dir_abs)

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
                round_robin_enabled=bool(rr_enabled),
                disable_lr_plateau=True,
            )

            override_path = os.path.join(out_dir_abs, "config_override.json")
            with open(override_path, "w") as f:
                json.dump(override, f, indent=2, sort_keys=True)

            print(f"\n{'='*70}")
            print(f"[RUN] {run_name}")
            print(f"[INFO] out_dir={out_dir_abs}")
            print(f"[INFO] epochs={args.epochs} ber_limit={args.ber_limit} eval_n_per_ber={args.eval_n_per_ber}")
            print(f"[INFO] training.batch_size={default_batch_size} training.max_train_windows={default_max_train_windows}")
            print(f"[INFO] round_robin_enabled={rr_enabled}")
            print(f"[INFO] loss_cfg={loss_cfg}")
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
                    epochs=int(args.epochs),
                    batch_size=int(default_batch_size) if default_batch_size is not None else None,
                    max_train_windows=int(default_max_train_windows) if default_max_train_windows is not None else None,
                    eval_n_per_ber=int(args.eval_n_per_ber),
                    eval_save_bits_npz=bool(eval_brier),
                )

            # Verify recon_type from effective_config.json (written by ConfigManager)
            active_type = _read_effective_recon_type(out_dir_abs)
            loss_tracking.setdefault(tag, []).append(active_type or "")

            # Collect RMSE from evaluator artifacts
            eval_per_ber_csv = os.path.join(out_dir_abs, "eval_per_ber.csv")
            rmse = _rmse_from_eval_per_ber(eval_per_ber_csv)

            # Collect Brier (from exported eval_bits.npz, if enabled)
            brier = np.nan
            if eval_brier:
                b = _brier_from_saved_eval_cache(out_dir_abs)
                if b is not None and np.isfinite(b):
                    brier = float(b)
                    print(f"[METRIC] brier_score={brier:.8f}")
                else:
                    print("[WARN] Brier score could not be computed (missing/invalid eval_bits.npz); logged as NaN.")

            row: Dict[str, Any] = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "variant": run_name,
                "recon_type": str(loss_cfg.get("recon_type", "")),
                "active_recon_type": str(active_type or ""),
                "epochs": int(args.epochs),
                "seed": seed,
                "bers": ",".join(str(b) for b in bers),
                "ber_limit": int(args.ber_limit),
                "eval_manifest": os.path.abspath(eval_manifest_path),
                "eval_n_files_manifest": eval_n,
                "eval_n_per_ber": int(args.eval_n_per_ber),
                "round_robin_enabled": bool(rr_enabled),
                "training_batch_size": int(default_batch_size) if default_batch_size is not None else np.nan,
                "training_max_train_windows": int(default_max_train_windows) if default_max_train_windows is not None else np.nan,
                "return_code": int(rc),
                "rmse_single": float(rmse) if np.isfinite(rmse) else np.nan,
                "rmse_is_finite": bool(np.isfinite(rmse)),
                "brier_score": float(brier) if np.isfinite(brier) else np.nan,
                "brier_is_finite": bool(np.isfinite(brier)),
                "out_dir": out_dir_abs,
            }

            # Copy useful config knobs into per-run log
            for k in [
                "validexp_lambda",
                "validexp_scope",
                "ieee_weighted_scope",
                "brier_lambda",
                "entropy_lambda",
                "entropy_scope",
                "validfloat_lambda",
                "validfloat_scope",
                "validfloat_forbid",
                "ieee_field_weights",
                "ieee_bit_weights_32",
                "bit_exp_base",
                "bit_exp_normalize",
            ]:
                if k in loss_cfg:
                    row[k] = loss_cfg[k]

            rows.append(row)
            pd.DataFrame([row]).to_csv(os.path.join(out_dir_abs, "exp0_eval.csv"), index=False)

    # ----------------------------
    # Loss verification summary (from effective_config.json)
    # ----------------------------
    print("\n" + "=" * 70)
    print("=== Loss Configuration Verification (via effective_config.json) ===")
    print("=" * 70)

    all_correct = True
    for tag, active_types in loss_tracking.items():
        unique_active = sorted(set([x for x in active_types if x]))

        requested = None
        for rr in rows:
            if rr.get("variant", "").startswith(f"cnn_{tag}_seed"):
                requested = str(rr.get("recon_type", ""))
                break

        if requested is None:
            print(f"✗ {tag:<34} no runs recorded?!")
            all_correct = False
            continue

        if len(unique_active) == 1 and unique_active[0].lower() == requested.lower():
            print(f"✓ {tag:<34} correctly used in all {len(active_types)} runs  (recon_type={requested})")
        else:
            print(f"✗ {tag:<34} had MISMATCHES / MISSING (requested={requested}):")
            if not unique_active:
                print("    <missing>: 0 runs had effective_config recon_type")
            else:
                for at in unique_active:
                    count = active_types.count(at)
                    print(f"    {at}: {count}/{len(active_types)} runs")
            all_correct = False

    if not all_correct:
        print("\n⚠️  WARNING: Loss configuration mismatches detected!")
        print("   Check 'active_recon_type' and ensure your loss handler supports the requested recon_type(s).")

    # ----------------------------
    # Aggregate logs
    # ----------------------------
    df = pd.DataFrame(rows)
    df["rmse_single"] = pd.to_numeric(df["rmse_single"], errors="coerce")
    df["brier_score"] = pd.to_numeric(df["brier_score"], errors="coerce")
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

    # RMSE stats
    rmse_stats = (
        df.groupby("recon_type")["rmse_single"]
        .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
        .reset_index()
        .sort_values("mean")
    )

    stats_path = os.path.join(out_root, "loss_sweep_stats.csv")
    rmse_stats.to_csv(stats_path, index=False)
    print("\n[STATS] RMSE")
    print(rmse_stats)
    print(f"[LOGGED] {stats_path}")

    # Brier stats
    brier_stats = (
        df.groupby("recon_type")["brier_score"]
        .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
        .reset_index()
        .sort_values("mean")
    )

    brier_path = os.path.join(out_root, "loss_sweep_brier_stats.csv")
    brier_stats.to_csv(brier_path, index=False)
    print("\n[STATS] Brier (calibration)")
    print(brier_stats)
    print(f"[LOGGED] {brier_path}")


if __name__ == "__main__":
    main()
