#!/usr/bin/env python3
"""
experiments/exp0.py
----------------------------------------------------------------------
Experiment 0: Loss sweep runner (UPDATED for early stopping + runner changes)

PURPOSE (simplified 2026-01-23):
- Sweep ONLY these recon losses for a clean thesis story:
    1) rmse                  (train with MSE; eval metric is RMSE)
    2) bce
    3) bce_ieee_weighted     (coarse field-level weighting)
    4) bce_ieee_bitexp       (fine-grain per-bit exponential weighting)

Key design:
- Uses experiments/exp_runner.py as a subprocess per run (process isolation).
- Forces identical evaluation across runs via a fixed eval manifest CSV.
- Forces uniform evaluation metric: RMSE across *all* losses (evaluator is RMSE-forced).
- Supports EARLY STOPPING (NEW) with an epoch cap (--epochs is max epochs).
- Optionally supports ReduceLROnPlateau (NEW).

CRITICAL FIXES (retained):
- Forces PathManager output under <out_root>
- Forces ABSOLUTE data dirs in overrides + runner cwd=REPO_ROOT
- Forces stratified evaluation flags
- Forces window-in -> center-out target semantics (so evaluator never sees Y as [N,RF,32])
- Robustly reads eval_per_ber.csv mean_rmse (and legacy fallbacks)

NEW (2026-01-28):
- Early stopping support (no longer forces --no_early_stop or early_stop.enabled=False)
- Adds discovery.mode="npz" to overrides (aligns with runner/discovery changes)
- Reads robust evaluator columns if present (mean_rmse_trim5, mean_rmse_q75) and
  computes overall means across BERs for logging.

Terminal overflow fix (retained):
- Streams exp_runner output to <out_dir>/runner_stdout.log
- Periodically refreshes a compact tail view in terminal (TTY only)

Output structure:
  <out_root>/
    eval_manifest.csv
    cnn_<loss>_seed<seed>/
      config_override.json
      effective_config.json
      runner_stdout.log
      eval_per_ber.csv
      eval_per_file.csv
      exp0_eval.csv
    loss_sweep_summary.csv
    loss_sweep_stats.csv

DROP-IN (updated 2026-01-28)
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
import time
from collections import deque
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

# Reuse YAML utilities from exp1_run (stable helpers)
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
# Metrics (RMSE from eval_per_ber.csv)
# ----------------------------------------------------------------------
def _metrics_from_eval_per_ber(eval_per_ber_csv: str) -> Dict[str, float]:
    """
    Robustly compute scalar metrics for this run from eval_per_ber.csv.

    Preferred schema (current Evaluator):
      - ber, mean_rmse, std_rmse, ...
      - mean_rmse_trim5, mean_rmse_q75 (optional)

    Legacy / alternate schemas:
      - rmse_model_mean, rmse_mu_mean, rmse_mean, rmse, ...

    Returns:
      {
        "rmse": <mean across BER rows>,
        "rmse_trim5": <mean across BER rows> (nan if missing),
        "rmse_q75": <mean across BER rows> (nan if missing),
      }
    """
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
            # fallback: any rmse* col
            if any("rmse" in str(c).lower() for c in df.columns):
                cols = [c for c in df.columns if str(c).lower().startswith("rmse")]
                if cols:
                    v = pd.to_numeric(df[cols[0]], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                    if len(v) > 0:
                        return float(v.mean())
            return float("nan")

        out["rmse"] = _mean_col(
            ["mean_rmse", "rmse_model_mean", "rmse_mu_mean", "rmse_mean", "rmse_model", "rmse"]
        )
        out["rmse_trim5"] = _mean_col(["mean_rmse_trim5", "rmse_trim5", "rmse_trim"])
        out["rmse_q75"] = _mean_col(["mean_rmse_q75", "rmse_q75"])

        return out
    except Exception as e:
        print(f"[WARN] Failed parsing {eval_per_ber_csv}: {e}")
        return out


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
# Override construction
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
    Match exp1_run_aoa_aoo override behavior + force RMSE eval for uniform reporting.
    """
    ov.setdefault("evaluation", {})
    if isinstance(ov["evaluation"], dict):
        ov["evaluation"]["n_per_ber"] = int(eval_n_per_ber)
        ov["evaluation"]["use_stratified"] = True

        # Uniform metric enforcement (evaluator already forces RMSE, but keep these for compat)
        ov["evaluation"]["eval_mode"] = "rmse"
        ov["evaluation"]["metric_mode"] = "rmse"
        ov["evaluation"]["force_rmse"] = True

    ov["eval_use_stratified"] = True
    ov["eval_mode"] = "rmse"
    ov["metric_mode"] = "rmse"
    ov["force_rmse"] = True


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
    # EARLY STOP / LR PLATEAU (NEW)
    early_stop_enabled: bool,
    early_stop_monitor: str,
    early_stop_mode: str,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_restore_best: bool,
    lr_plateau_enabled: bool,
    lr_plateau_monitor: str,
    lr_plateau_patience: int,
    lr_plateau_factor: float,
    lr_plateau_min_lr: float,
) -> Dict[str, Any]:
    """
    JSON override consumed by ConfigManager(config_override).
    """
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)
    ov["ber_limit"] = int(ber_limit)

    ov["loss"] = copy.deepcopy(loss_cfg) if isinstance(loss_cfg, dict) else {}

    # Paths: FORCE under exp0 out_root and ABSOLUTE data dirs
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs_dataset_root),  # dataset root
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

    # Discovery (align with runner: NPZ)
    ov["discovery"] = {"mode": "npz"}

    # Disable curriculum
    ov["train_curriculum"] = {"enabled": False, "per_epoch": False}
    ov["curriculum"] = {"enabled": False, "per_epoch": False}

    # Training controls
    tr: Dict[str, Any] = {
        "epochs": int(epochs),  # maximum epochs; ES may stop earlier
        "balance_ber": True,
        "train_bers": [int(b) for b in bers],
        "mode": "round_robin" if round_robin_enabled else "standard",
        "round_robin": {
            "enabled": bool(round_robin_enabled),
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

    # Mirror common top-level keys (harmless)
    if batch_size is not None:
        ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)
    ov["epochs"] = int(epochs)

    # Early stopping
    ov["early_stop"] = {
        "enabled": bool(early_stop_enabled),
        "monitor": str(early_stop_monitor),
        "mode": str(early_stop_mode),
        "patience": int(early_stop_patience),
        "min_delta": float(early_stop_min_delta),
        "restore_best_weights": bool(early_stop_restore_best),
    }

    # LR plateau (optional)
    ov["lr_plateau"] = {
        "enabled": bool(lr_plateau_enabled),
        "monitor": str(lr_plateau_monitor),
        "mode": "min",
        "patience": int(lr_plateau_patience),
        "factor": float(lr_plateau_factor),
        "min_lr": float(lr_plateau_min_lr),
    }

    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    # Eval manifest wiring (kept for exp0 consistency)
    ov["eval_manifest"] = str(eval_manifest_path)
    ov["eval_manifest_path"] = str(eval_manifest_path)
    ov["eval_pairs_csv"] = str(eval_manifest_path)
    ov["eval_n_files"] = int(eval_n_files)

    # Match exp1 evaluation flags + force RMSE eval mode
    _apply_exp1_style_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # Ensure window-in -> center-out targets
    _apply_center_only_task_semantics(ov)

    return ov


# ----------------------------------------------------------------------
# Terminal overflow fix: stream runner output to a file + periodic tail refresh
# ----------------------------------------------------------------------
def _clear_screen() -> None:
    """Clear terminal screen (best-effort)."""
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
    no_early_stop: bool,
    early_stop_monitor: str = "val_loss",
    clear_every_s: int = 120,
    tail_lines: int = 80,
    extra_env: Optional[Dict[str, str]] = None,
) -> int:
    """
    Launch exp_runner.py for one run.

    To avoid terminal/VSCode output overflow:
    - Stream exp_runner stdout+stderr to <out_dir>/runner_stdout.log
    - Periodically clear and print a compact "tail" view (last N lines)
    - Never interrupts training; full fidelity is preserved in the log file.

    If stdout is not a TTY (e.g., piped), we do NOT clear the screen.
    """
    cmd = [
        sys.executable,
        "-u",  # unbuffered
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
    ]

    if bool(no_early_stop):
        cmd += ["--no_early_stop"]
    else:
        # Match exp2_decoders style if supported by the runner
        cmd += ["--early_stop_monitor", str(early_stop_monitor)]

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

    # Stream output ourselves so we can control console verbosity.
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

        # Initial refresh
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
                # Drain any remaining buffered lines
                rest = p.stdout.read()
                if rest:
                    for ln in rest.splitlines(True):
                        lf.write(ln)
                        tail.append(ln)
                    lf.flush()
                break

        # Final view
        _refresh(p.returncode)
        return int(p.returncode)


# ----------------------------------------------------------------------
# New: per-bit exponential weights (IEEE-754 layout)
# ----------------------------------------------------------------------
def _make_ieee32_bitexp_weights(base: float, normalize: str = "mean1") -> List[float]:
    """
    32-length per-bit weight vector for IEEE-754 float32:
      idx 0: sign
      idx 1..8: exponent (MSB..LSB)
      idx 9..31: mantissa (MSB..LSB)

    Weights increase exponentially with "significance":
      sign highest; exponent next; mantissa lowest; within each field MSB>...>LSB.

    normalize:
      - "mean1": scale so mean(weights)=1
      - "none": no scaling
    """
    b = float(base)
    if not np.isfinite(b) or b <= 1.0:
        raise ValueError(f"--bit_exp_base must be > 1.0; got {base}")

    w = np.ones((32,), dtype=np.float32)

    # Mantissa 23 bits: idx 9..31 (MSB at 9, LSB at 31)
    for pwr, idx in enumerate(range(31, 8, -1)):  # 31..9
        w[idx] = b ** float(pwr)

    # Exponent 8 bits: idx 1..8 (MSB at 1, LSB at 8)
    for pwr, idx in enumerate(range(8, 0, -1)):  # 8..1
        w[idx] = b ** float(23 + pwr)

    # Sign bit
    w[0] = b ** float(31)

    if str(normalize).lower() == "mean1":
        w = w / (float(w.mean()) + 1e-8)

    return w.astype(np.float32).tolist()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True, help="Path to CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)")
    ap.add_argument(
        "--runner",
        default=os.path.join("experiments", "exp_runner.py"),
        help="Path to exp_runner.py (default: experiments/exp_runner.py)",
    )
    ap.add_argument("--out_root", default=os.path.join("results", "exp0_loss"), help="Output root")

    ap.add_argument("--repeats", type=int, default=10, help="Independent runs per loss (different seeds)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; actual seed = seed_base + r")

    ap.add_argument("--epochs", type=int, default=30, help="Max epochs (early stopping may stop earlier).")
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

    # Bitexp controls (only used for the bitexp loss variant)
    ap.add_argument(
        "--bit_exp_base",
        type=float,
        default=1.10,
        help="Base for exponential per-bit weights (must be >1.0). Recommended 1.05..1.20.",
    )
    ap.add_argument(
        "--no_bitexp",
        action="store_true",
        help="Disable the bce_ieee_bitexp loss variant.",
    )

    # ----------------------------
    # NEW: Early stopping + LR plateau knobs
    # ----------------------------
    ap.add_argument("--early_stop", action="store_true", help="Enable early stopping.")
    ap.add_argument("--early_stop_monitor", type=str, default="val_loss", help="Metric to monitor.")
    ap.add_argument("--early_stop_mode", type=str, default="min", choices=["min", "max"], help="min or max.")
    ap.add_argument("--early_stop_patience", type=int, default=10, help="Patience epochs.")
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Minimum improvement.")
    ap.add_argument("--early_stop_restore_best", action="store_true", help="Restore best weights.")

    ap.add_argument("--lr_plateau", action="store_true", help="Enable ReduceLROnPlateau.")
    ap.add_argument("--lr_plateau_monitor", type=str, default="val_loss")
    ap.add_argument("--lr_plateau_patience", type=int, default=5)
    ap.add_argument("--lr_plateau_factor", type=float, default=0.5)
    ap.add_argument("--lr_plateau_min_lr", type=float, default=1e-6)

    # Terminal overflow controls
    ap.add_argument(
        "--clear_every_s",
        type=int,
        default=120,
        help="If >0 and stdout is a TTY, clear the screen and reprint tail every N seconds (default 120).",
    )
    ap.add_argument(
        "--tail_lines",
        type=int,
        default=80,
        help="How many runner log lines to show after each refresh (default 80).",
    )

    ap.add_argument("--dry_run", action="store_true", help="Print commands but do not execute exp_runner.")
    args = ap.parse_args()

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

    # Determine batch_size / max_train_windows defaults (runner reads training.*)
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

    # Force dirs like exp1_run_aoa_aoo.py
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

    # Build / load fixed eval set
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
    # Loss variants (ONLY the 4 you want)
    # ----------------------------
    base_ieee_weights = {
        "sign": 6.0,
        "exp_msb": 10.0,
        "exp_lsb": 6.0,
        "mant_msb": 2.0,
        "mant_lsb": 1.0,
    }

    loss_variants: List[Tuple[str, Dict[str, Any]]] = [
        # "rmse" label, but training recon_type is mse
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
                    # If your losses.py expects a different name, change this string (or add alias there).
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
                # ES/LR
                early_stop_enabled=bool(args.early_stop),
                early_stop_monitor=str(args.early_stop_monitor),
                early_stop_mode=str(args.early_stop_mode),
                early_stop_patience=int(args.early_stop_patience),
                early_stop_min_delta=float(args.early_stop_min_delta),
                early_stop_restore_best=bool(args.early_stop_restore_best),
                lr_plateau_enabled=bool(args.lr_plateau),
                lr_plateau_monitor=str(args.lr_plateau_monitor),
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
            print(f"[INFO] round_robin_enabled={rr_enabled}")
            print(f"[INFO] early_stop={bool(args.early_stop)} monitor={args.early_stop_monitor} patience={args.early_stop_patience}")
            print(f"[INFO] lr_plateau={bool(args.lr_plateau)} monitor={args.lr_plateau_monitor} patience={args.lr_plateau_patience}")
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
                    no_early_stop=not bool(args.early_stop),
                    early_stop_monitor=str(args.early_stop_monitor),
                    clear_every_s=int(args.clear_every_s),
                    tail_lines=int(args.tail_lines),
                )

            # Verify recon_type from effective_config.json (written by ConfigManager)
            active_type = _read_effective_recon_type(out_dir_abs)
            loss_tracking.setdefault(tag, []).append(active_type or "")

            # Collect metrics from evaluator artifacts
            eval_per_ber_csv = os.path.join(out_dir_abs, "eval_per_ber.csv")
            mets = _metrics_from_eval_per_ber(eval_per_ber_csv)

            row: Dict[str, Any] = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "loss_tag": tag,  # thesis-facing label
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
                "round_robin_enabled": bool(rr_enabled),
                "training_batch_size": int(default_batch_size) if default_batch_size is not None else np.nan,
                "training_max_train_windows": int(default_max_train_windows) if default_max_train_windows is not None else np.nan,
                "early_stop_enabled": bool(args.early_stop),
                "early_stop_monitor": str(args.early_stop_monitor),
                "early_stop_patience": int(args.early_stop_patience),
                "lr_plateau_enabled": bool(args.lr_plateau),
                "return_code": int(rc),
                "rmse_single": float(mets["rmse"]) if np.isfinite(mets["rmse"]) else np.nan,
                "rmse_trim5_single": float(mets["rmse_trim5"]) if np.isfinite(mets["rmse_trim5"]) else np.nan,
                "rmse_q75_single": float(mets["rmse_q75"]) if np.isfinite(mets["rmse_q75"]) else np.nan,
                "rmse_is_finite": bool(np.isfinite(mets["rmse"])),
                "out_dir": out_dir_abs,
                "runner_log": os.path.join(out_dir_abs, "runner_stdout.log"),
            }

            # Copy useful config knobs into per-run log
            for k in [
                "ieee_weighted_scope",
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
            if rr.get("loss_tag", "") == tag:
                requested = str(rr.get("recon_type", ""))
                break

        if requested is None:
            print(f"✗ {tag:<22} no runs recorded?!")
            all_correct = False
            continue

        if len(unique_active) == 1 and unique_active[0].lower() == requested.lower():
            print(f"✓ {tag:<22} correctly used in all {len(active_types)} runs  (recon_type={requested})")
        else:
            print(f"✗ {tag:<22} had MISMATCHES / MISSING (requested={requested}):")
            if not unique_active:
                print("    <missing>: 0 runs had effective_config recon_type")
            else:
                for at in unique_active:
                    count = active_types.count(at)
                    print(f"    {at}: {count}/{len(active_types)} runs")
            all_correct = False

    if not all_correct:
        print("\n⚠️  WARNING: Loss configuration mismatches detected!")
        print("   Check 'active_recon_type' and ensure training/losses.py supports the requested recon_type(s).")

    # ----------------------------
    # Aggregate logs
    # ----------------------------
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

    # Stats (group by thesis-facing label)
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


if __name__ == "__main__":
    main()