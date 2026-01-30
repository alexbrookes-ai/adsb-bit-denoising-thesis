#!/usr/bin/env python3
"""
experiments/exp1_run_gnn_encoders.py
----------------------------------------------------------------------
Exp1: GNN encoder variant sweep (exp_runner.py orchestrator wrapper)

CRITICAL BEHAVIOR (UPDATED 2026-01-30):
- ALWAYS uses experiments/exp_runner.py (subprocess per run).
- Round-robin training is DEFAULT ON (disable with --no_round_robin).
- Forces ABSOLUTE data dirs and runner cwd=REPO_ROOT.
- Forces output under <out_root>/<run_name>.
- Forces RMSE reconstruction loss everywhere:
    loss.recon_type = "rmse"
- Forces evaluation metric to RMSE everywhere (stratified per BER).
- Avoids terminal overflow:
    streams runner stdout/stderr to <out_dir>/runner_stdout.log
    prints an optional TTY dashboard periodically.

EARLY STOPPING:
- Default behavior remains the prior "fixed-epoch story":
    * NO curriculum
    * NO early stopping
    * NO LR plateau
- Enable early stopping explicitly with:
    --early_stop   (and optionally tune patience/min_delta/monitor/etc.)
  When enabled:
    * This wrapper stops passing --no_early_stop to exp_runner.
    * This wrapper writes early_stop settings into config_override.json.

BUGFIX:
- _finalize_job() correctly appends per-BER rows (iterates ber_rows).

Notes:
- This wrapper does NOT depend on parsing runner stdout for metrics. It reads:
    <out_dir>/eval_per_ber.csv
    <out_dir>/eval_per_file.csv (optional robust stats)
    <out_dir>/effective_config.json

----------------------------------------------------------------------
Example (single GPU, smoke):
  rm -rf results/exp1_smoke_gnn && \
  TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
  python3 experiments/exp1_run_gnn_encoders.py \
    --out_root results/exp1_smoke_gnn \
    --noise_dir data/Train_Validation \
    --clean_dir data/datasets/lla_u32_v1 \
    --epochs 1 --batch_size 32 --max_train_windows 64 \
    --eval_n_per_ber 2 --repeats 1 --gpus 0 --skip_aoo

Example (early stopping on, long cap):
  rm -rf results/exp1_gnn_es && \
  TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
  python3 experiments/exp1_run_gnn_encoders.py \
    --out_root results/exp1_gnn_es \
    --noise_dir data/Train_Validation \
    --clean_dir data/datasets/lla_u32_v1 \
    --epochs 300 --early_stop --early_patience 20 --early_min_delta 1e-4 \
    --eval_n_per_ber 20 --repeats 5 --gpus 0 --skip_aoo --clean_results
----------------------------------------------------------------------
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
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Repo root MUST be set before importing repo modules
# ----------------------------------------------------------------------
EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required for exp1_run_gnn_encoders.py") from e

try:
    import pandas as pd
except Exception:
    pd = None

# Reuse stable YAML helpers from exp1_run.py (do not run exp1_run.py itself)
from experiments.exp1_run import load_yaml, deep_update, ensure_dirs

# ----------------------------------------------------------------------
# Defaults / Config lists (GNN encoder variants)
# ----------------------------------------------------------------------
CFG_DIR_DEFAULT = os.path.join(EXP_DIR, "configs")

AOA_GNN_ENCODER_CONFIGS = [
    "exp1_gnn_w8_base.yaml",
    "exp1_gnn_w8_attn.yaml",
    "exp1_gnn_sef_base.yaml",
    "exp1_gnn_sef_attn.yaml",
]

AOO_GNN_ENCODER_CONFIGS = []  # optional AoO configs

FORCED_CLEAN_DIR_REL = os.path.join("data", "datasets", "lla_u32_v1")
FORCED_NOISE_DIR_REL = os.path.join("data", "Train_Validation")

# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _clear_screen() -> None:
    try:
        if sys.stdout.isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
    except Exception:
        pass


def _tail_file(path: str, n_lines: int = 60, max_bytes: int = 256_000) -> List[str]:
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
    lines = _tail_file(path, n_lines=40)
    for ln in reversed(lines):
        s = ln.strip()
        if s:
            return s
    return ""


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


def _canonical_clean_dir(clean_dir: str) -> str:
    """
    Allow clean_dir to be dataset root or clean_csv.
    If dataset root is provided and clean_csv exists, use it for pairing.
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
    if not clean_dir:
        return clean_dir
    cd = os.path.abspath(clean_dir)
    if os.path.basename(os.path.normpath(cd)) == "clean_csv":
        return os.path.abspath(os.path.join(cd, ".."))
    return cd


def _forced_dirs_abs_or_fallback() -> Tuple[str, str]:
    forced_clean = os.path.abspath(os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL))
    forced_noise = os.path.abspath(os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL))
    return forced_clean, forced_noise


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

            if ber_col is None or mean_col is None:
                return [], float("nan")

            for _, r in df.iterrows():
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
        else:
            with open(eval_per_ber_csv, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                raw = list(rdr)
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


def _parse_eval_per_file_rmse_stats(
    eval_per_file_csv: str,
    *,
    trim_pct: float = 0.10,
    q: float = 0.75,
) -> Dict[int, Dict[str, float]]:
    """
    Returns per-BER robust stats computed from eval_per_file.csv (per-file RMSEs).

    Output:
      { ber_int: {
          "trimmed_mean_rmse": float,
          "q75_rmse": float,
          "n_files": int
        }, ... }

    Notes:
    - trim_pct is symmetric (drop trim_pct from each tail).
    - If n is too small to trim, trimmed_mean_rmse falls back to mean.
    """
    if not os.path.isfile(eval_per_file_csv):
        return {}

    trim_pct = float(trim_pct)
    q = float(q)

    if not (0.0 <= trim_pct < 0.5):
        raise ValueError(f"trim_pct must be in [0,0.5); got {trim_pct}")
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0,1); got {q}")

    rows: List[Dict[str, Any]] = []
    if pd is not None:
        df = pd.read_csv(eval_per_file_csv)
        if df is None or df.empty:
            return {}
        rows = df.to_dict(orient="records")
    else:
        with open(eval_per_file_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return {}

    cols = set(rows[0].keys())

    def _colpick(cands: List[str]) -> Optional[str]:
        for c in cands:
            if c in cols:
                return c
        return None

    ber_col = _colpick(["ber", "BER"])
    rmse_col = _colpick(["rmse", "RMSE", "rmse_center", "rmse_mu", "rmse_model"])

    if ber_col is None or rmse_col is None:
        return {}

    by_ber: Dict[int, List[float]] = {}
    for r in rows:
        b = _to_int(r.get(ber_col, None), default=-1)
        v = _to_float(r.get(rmse_col, None))
        if b < 0 or not math.isfinite(v):
            continue
        by_ber.setdefault(int(b), []).append(float(v))

    out: Dict[int, Dict[str, float]] = {}
    for b, vals in by_ber.items():
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        n = int(arr.size)
        if n == 0:
            continue

        arr_sorted = np.sort(arr)

        qv = float(np.quantile(arr_sorted, q))

        k = int(math.floor(trim_pct * n))
        if n - 2 * k <= 0:
            tm = float(np.mean(arr_sorted))
        else:
            tm = float(np.mean(arr_sorted[k : n - k]))

        out[int(b)] = {
            "trimmed_mean_rmse": float(tm),
            "q75_rmse": float(qv),
            "n_files": float(n),
        }

    return out


def _read_effective_config_field(out_dir: str, path: List[str]) -> Any:
    p = os.path.join(out_dir, "effective_config.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cur: Any = cfg
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur
    except Exception:
        return None


def _build_override_dict(
    *,
    run_name: str,
    out_root_abs: str,
    out_dir_abs: str,
    clean_dir_abs_dataset_root: str,
    noise_dir_abs: str,
    seed: int,
    epochs: int,
    batch_size: int,
    max_train_windows: Optional[int],
    bers: List[int],
    eval_n_per_ber: int,
    rr_enabled: bool,
    early_stop_enabled: bool,
    early_monitor: str,
    early_mode: str,
    early_patience: int,
    early_min_delta: float,
    early_restore_best: bool,
    early_start_epoch: int,
    ao_k: Optional[int] = None,
    ao_stride: Optional[int] = None,
) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)

    # ---------------- Loss: FORCE RMSE everywhere ----------------
    # NOTE: exp_runner.py must support loss.recon_type="rmse".
    ov["loss"] = {
        "recon_type": "rmse",
    }

    # ---------------- Paths: FORCE absolute dirs + output locations ----------------
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs_dataset_root),  # dataset root (lla_u32_v1)
        "noise_dir": str(noise_dir_abs),
    }

    # top-level mirrors
    ov["output_dir"] = str(out_dir_abs)
    ov["clean_dir"] = str(clean_dir_abs_dataset_root)
    ov["noise_dir"] = str(noise_dir_abs)
    ov["train_noise_dir"] = str(noise_dir_abs)

    ov["data"] = {
        "clean_dir": str(clean_dir_abs_dataset_root),
        "noise_dir": str(noise_dir_abs),
        "train_noise_dir": str(noise_dir_abs),
    }

    # ---------------- Disable curriculum / LR plateau ----------------
    ov["train_curriculum"] = {"enabled": False, "per_epoch": False}
    ov["curriculum"] = {"enabled": False, "per_epoch": False}
    ov["lr_plateau"] = {"enabled": False}

    # ---------------- Early stopping (default OFF for backward-compat) ----------------
    if not bool(early_stop_enabled):
        ov["early_stop"] = {"enabled": False}
    else:
        ov["early_stop"] = {
            "enabled": True,
            "monitor": str(early_monitor),
            "mode": str(early_mode),
            "patience": int(early_patience),
            "min_delta": float(early_min_delta),
            "restore_best_weights": bool(early_restore_best),
            "start_epoch": int(early_start_epoch),
        }

    # ---------------- Training controls ----------------
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "train_bers": [int(b) for b in bers],
        "mode": "round_robin" if rr_enabled else "standard",
        "round_robin": {
            "enabled": bool(rr_enabled),
            "yield_named_inputs": True,
            "input_name_x": "x_in",
            "input_name_adj": "adj_in",
        },
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)

    tr["balance_ber"] = False if rr_enabled else True
    ov["training"] = tr

    # legacy/top-level mirrors
    ov["epochs"] = int(epochs)
    ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)

    # ---------------- Evaluation: FORCE RMSE + stratified ----------------
    _apply_rmse_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # ---------------- Center-only semantics ----------------
    _apply_center_only_task_semantics(ov)

    # ---------------- AoO knobs (optional) ----------------
    if ao_k is not None:
        ov["ao_k"] = int(ao_k)
        ov.setdefault("superwindow", {})
        if isinstance(ov["superwindow"], dict):
            ov["superwindow"]["ao_k"] = int(ao_k)

    if ao_stride is not None:
        ov["ao_stride"] = int(ao_stride)
        ov.setdefault("superwindow", {})
        if isinstance(ov["superwindow"], dict):
            ov["superwindow"]["ao_stride"] = int(ao_stride)

    return ov


@dataclass
class Job:
    run_name: str
    config_name: str
    config_path: str
    out_dir: str
    override_path: str
    seed: int
    is_aoo: bool
    ao_k: Optional[int]
    ao_stride: Optional[int]


@dataclass
class ActiveJob:
    job: Job
    gpu_id: str
    proc: subprocess.Popen
    start_ts: float
    log_path: str


def _spawn_job(
    *,
    runner_py: str,
    python_exe: str,
    job: Job,
    gpu_id: str,
    epochs: int,
    batch_size: int,
    max_train_windows: Optional[int],
    eval_n_per_ber: int,
    rr_enabled: bool,
    early_stop_enabled: bool,
) -> ActiveJob:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    ensure_dirs(job.out_dir)
    log_path = os.path.join(job.out_dir, "runner_stdout.log")
    lf = open(log_path, "w", encoding="utf-8", errors="replace")

    cmd = [
        python_exe,
        "-u",
        runner_py,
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
    ]

    # Backward-compatible default: force ES off unless explicitly enabled
    if not bool(early_stop_enabled):
        cmd += ["--no_early_stop"]

    cmd += ["--batch_size", str(int(batch_size))]
    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]

    # RR: default ON
    if rr_enabled:
        cmd += ["--round_robin"]

    # Optional AoO flags
    if job.is_aoo:
        if job.ao_k is not None:
            cmd += ["--ao_k", str(int(job.ao_k))]
        if job.ao_stride is not None:
            cmd += ["--ao_stride", str(int(job.ao_stride))]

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
    ap = argparse.ArgumentParser(description="Exp1 GNN encoder sweep (FORCED exp_runner.py, RR default).")

    ap.add_argument("--configs_dir", default=CFG_DIR_DEFAULT, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--runner", default=os.path.join("experiments", "exp_runner.py"), help="Path to exp_runner.py")

    # Back-compat flag (deprecated)
    ap.add_argument("--run_one_path", default=None, help="DEPRECATED/IGNORED (exp_runner.py is forced).")

    ap.add_argument("--out_root", default=os.path.join("results", "exp1"), help="Output root for runs")
    ap.add_argument("--run_prefix", default="", help="Optional prefix for run_name folders")

    # Data dirs
    ap.add_argument("--noise_dir", default=None, help="Noise dir (e.g., data/Train_Validation)")
    ap.add_argument("--clean_dir", default=None, help="Clean dataset root OR clean_csv (e.g., data/datasets/lla_u32_v1)")

    # Training params
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_train_windows", type=int, default=256)

    # Eval
    ap.add_argument("--eval_n_per_ber", type=int, default=100)
    ap.add_argument("--train_bers", type=str, default="10,20,30,40")

    # RR default ON
    ap.add_argument("--no_round_robin", action="store_true", help="Disable round-robin training (default: ON).")

    # Repeats / seed base
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed_base", type=int, default=1337)

    # AoO stage toggles
    ap.add_argument("--skip_aoo", action="store_true", help="Skip AoO stage (default recommended for GNN encoder sweep).")

    # Robust stats from eval_per_file.csv
    ap.add_argument("--trim_pct", type=float, default=0.10, help="Symmetric trim fraction for trimmed RMSE (per BER).")
    ap.add_argument("--q75", type=float, default=0.75, help="Quantile for q75 RMSE (per BER).")

    # Early stopping (default OFF for backward compat)
    ap.add_argument("--early_stop", action="store_true", help="Enable early stopping (default: OFF).")
    ap.add_argument("--early_monitor", type=str, default="val_loss", help="EarlyStopping monitor (default: val_loss).")
    ap.add_argument(
        "--early_mode",
        type=str,
        default="min",
        choices=["min", "max", "auto"],
        help="EarlyStopping mode (default: min).",
    )
    ap.add_argument("--early_patience", type=int, default=20, help="EarlyStopping patience (default: 20).")
    ap.add_argument("--early_min_delta", type=float, default=1e-4, help="EarlyStopping min_delta (default: 1e-4).")

    rb = ap.add_mutually_exclusive_group()
    rb.add_argument("--early_restore_best", action="store_true", help="Restore best weights (default when ES on).")
    rb.add_argument("--no_early_restore_best", action="store_true", help="Do not restore best weights.")

    ap.add_argument(
        "--early_start_epoch",
        type=int,
        default=0,
        help="Do not check early stop until this epoch (default: 0).",
    )

    # Multi-GPU scheduling
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="TTY dashboard refresh seconds.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job.")
    ap.add_argument("--dry_run", action="store_true", help="Write overrides + print plan, but do not execute.")
    ap.add_argument("--clean_results", action="store_true", help="rm -rf <out_root>/<run_name> before running jobs.")

    args = ap.parse_args()

    if args.run_one_path:
        print(f"[WARN] --run_one_path is deprecated and ignored. Using exp_runner.py instead of: {args.run_one_path}")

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

    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    rr_enabled = not bool(args.no_round_robin)

    # Data dirs: force ABSOLUTE, prefer CLI; else forced fallback
    fallback_clean, fallback_noise = _forced_dirs_abs_or_fallback()
    noise_dir_abs = os.path.abspath(args.noise_dir) if args.noise_dir else os.path.abspath(fallback_noise)
    clean_dir_abs = os.path.abspath(args.clean_dir) if args.clean_dir else os.path.abspath(fallback_clean)

    clean_dir_for_pairing = _canonical_clean_dir(clean_dir_abs)
    clean_dir_dataset_root_abs = _dataset_root_from_clean_dir(clean_dir_abs)

    if not os.path.isdir(noise_dir_abs) or not os.path.isdir(clean_dir_for_pairing):
        print("[WARN] You did not pass --noise_dir and/or --clean_dir, or they don't exist.")
        print(f"       noise_dir_abs={noise_dir_abs} exists={os.path.isdir(noise_dir_abs)}")
        print(f"       clean_dir_abs={clean_dir_abs} exists={os.path.isdir(clean_dir_abs)}")
        print(f"       clean_dir_for_pairing={clean_dir_for_pairing} exists={os.path.isdir(clean_dir_for_pairing)}")

    base_cfg = load_yaml(base_yaml) or {}
    base_rf = int(base_cfg.get("receptive_field", 33))
    default_ao_stride = int(base_rf)

    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip() != ""]
    if not gpu_ids:
        gpu_ids = ["0"]

    # Early stopping effective params
    early_stop_enabled = bool(args.early_stop)
    early_restore_best = True
    if early_stop_enabled:
        early_restore_best = False if bool(args.no_early_restore_best) else True
        if bool(args.early_restore_best):
            early_restore_best = True

    # ------------------------------------------------------------------
    # Plan jobs
    # ------------------------------------------------------------------
    jobs: List[Job] = []

    def _add_jobs_for_config(config_name: str, is_aoo: bool) -> None:
        cfg_path = os.path.join(configs_dir, config_name)
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Missing config: {cfg_path}")

        base_name = config_name.replace("exp1_", "").replace(".yaml", "")
        for rep in range(max(1, int(args.repeats))):
            seed = int(args.seed_base) + int(rep)
            run_name = base_name if int(args.repeats) == 1 else f"{base_name}_rep{rep}"
            if is_aoo:
                run_name = f"{run_name}_aoo"
            if str(args.run_prefix).strip():
                run_name = f"{str(args.run_prefix).strip()}_{run_name}"

            out_dir = os.path.abspath(os.path.join(out_root_abs, run_name))

            if bool(args.clean_results) and os.path.isdir(out_dir):
                print(f"[CLEAN] rm -rf {out_dir}")
                try:
                    subprocess.run(["rm", "-rf", out_dir], check=False)
                except Exception:
                    pass

            ensure_dirs(out_dir)

            ov = _build_override_dict(
                run_name=run_name,
                out_root_abs=out_root_abs,
                out_dir_abs=out_dir,
                clean_dir_abs_dataset_root=clean_dir_dataset_root_abs,
                noise_dir_abs=noise_dir_abs,
                seed=seed,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                bers=bers,
                eval_n_per_ber=int(args.eval_n_per_ber),
                rr_enabled=bool(rr_enabled),
                early_stop_enabled=bool(early_stop_enabled),
                early_monitor=str(args.early_monitor),
                early_mode=str(args.early_mode),
                early_patience=int(args.early_patience),
                early_min_delta=float(args.early_min_delta),
                early_restore_best=bool(early_restore_best),
                early_start_epoch=int(args.early_start_epoch),
                ao_k=4 if is_aoo else None,
                ao_stride=default_ao_stride if is_aoo else None,
            )

            override_path = os.path.join(out_dir, "config_override.json")
            with open(override_path, "w", encoding="utf-8") as f:
                json.dump(ov, f, indent=2, sort_keys=True)

            jobs.append(
                Job(
                    run_name=run_name,
                    config_name=config_name,
                    config_path=cfg_path,
                    out_dir=out_dir,
                    override_path=override_path,
                    seed=seed,
                    is_aoo=bool(is_aoo),
                    ao_k=4 if is_aoo else None,
                    ao_stride=default_ao_stride if is_aoo else None,
                )
            )

    for cn in AOA_GNN_ENCODER_CONFIGS:
        _add_jobs_for_config(cn, is_aoo=False)

    if (not bool(args.skip_aoo)) and AOO_GNN_ENCODER_CONFIGS:
        for cn in AOO_GNN_ENCODER_CONFIGS:
            _add_jobs_for_config(cn, is_aoo=True)

    total_jobs = len(jobs)
    if total_jobs == 0:
        print("[INFO] No jobs to run (config lists empty or all skipped). Exiting.")
        return

    # ------------------------------------------------------------------
    # Print plan summary
    # ------------------------------------------------------------------
    print("=" * 90)
    print("GNN ENCODER SWEEP (FORCED exp_runner.py + RR default + PER-BER EVAL)")
    print("=" * 90)
    print(f"Runner: {runner_py}")
    print(f"AoA configs: {len(AOA_GNN_ENCODER_CONFIGS)}")
    print(f"AoO configs: {len(AOO_GNN_ENCODER_CONFIGS)} (skip_aoo={int(bool(args.skip_aoo))})")
    print()
    print(f"Epoch cap: {int(args.epochs)} | Batch: {int(args.batch_size)} | Max windows: {int(args.max_train_windows)}")
    print(f"Eval n/BER: {int(args.eval_n_per_ber)}")
    print(f"Repeats: {int(args.repeats)} | Base seed: {int(args.seed_base)}")
    print()
    print(f"out_root: {out_root_abs}")
    print(f"FORCED noise_dir: {noise_dir_abs}")
    print(f"FORCED clean_dir (dataset root): {clean_dir_dataset_root_abs}")
    print(f"FORCED clean_dir (pairing):      {clean_dir_for_pairing}")
    print()
    print(f"RR default: {'ON' if rr_enabled else 'OFF'}")
    print("Loss: rmse")
    print(f"Eval: RMSE stratified per BER (train_bers={bers})")
    print()
    if early_stop_enabled:
        print("Early stopping: ON")
        print(
            f"  monitor={args.early_monitor} mode={args.early_mode} "
            f"patience={int(args.early_patience)} min_delta={float(args.early_min_delta)} "
            f"restore_best={int(bool(early_restore_best))} start_epoch={int(args.early_start_epoch)}"
        )
    else:
        print("Early stopping: OFF (fixed-epoch story; passes --no_early_stop)")
    print()
    print(f"GPUs: {gpu_ids} (parallel slots={len(gpu_ids)})")
    print(f"Total runs planned: {total_jobs}")
    print("=" * 90)
    print()

    if bool(args.dry_run):
        print("[DRY RUN] Overrides written. Jobs planned:")
        for j in jobs:
            print(f"  - {j.run_name:>22}  config={j.config_name:<22} seed={j.seed:<6} is_aoo={int(j.is_aoo)}")
        return

    # ------------------------------------------------------------------
    # Scheduler loop
    # ------------------------------------------------------------------
    pending: List[Job] = list(jobs)
    active: Dict[str, ActiveJob] = {}
    completed: int = 0

    t0 = time.time()
    last_refresh = 0.0
    refresh_s = max(5, int(args.refresh_s))
    tail_lines = max(5, int(args.tail_lines))

    run_manifest: List[Dict[str, Any]] = []
    per_ber_rows_all: List[Dict[str, Any]] = []

    def _refresh_dashboard() -> None:
        if not sys.stdout.isatty():
            return
        _clear_screen()
        elapsed = time.time() - t0
        print("=" * 90)
        print("GNN SWEEP DASHBOARD")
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
                aj = a.job
                rc = a.proc.poll()
                st = time.time() - a.start_ts
                last = _last_nonempty_line(a.log_path)
                print(
                    f"[GPU {gid}] pid={a.proc.pid}  run={aj.run_name}  elapsed_min={st/60.0:.1f}  "
                    f"rc={rc if rc is not None else 'RUN'}"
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

        job = a.job
        rc = int(a.proc.returncode) if a.proc.returncode is not None else -999
        elapsed_s = time.time() - a.start_ts

        eval_per_ber = os.path.join(job.out_dir, "eval_per_ber.csv")
        ber_rows, overall_rmse = _parse_eval_per_ber_rmse(eval_per_ber)

        eval_per_file = os.path.join(job.out_dir, "eval_per_file.csv")
        robust = _parse_eval_per_file_rmse_stats(
            eval_per_file,
            trim_pct=float(args.trim_pct),
            q=float(args.q75),
        )

        active_recon = _read_effective_config_field(job.out_dir, ["loss", "recon_type"])
        active_eval_mode = _read_effective_config_field(job.out_dir, ["evaluation", "eval_mode"])
        active_rr = _read_effective_config_field(job.out_dir, ["training", "round_robin", "enabled"])
        active_es = _read_effective_config_field(job.out_dir, ["early_stop", "enabled"])

        mrow: Dict[str, Any] = {
            "timestamp": _now_iso(),
            "run_name": job.run_name,
            "config": job.config_name,
            "seed": int(job.seed),
            "is_aoo": bool(job.is_aoo),
            "gpu_id": str(a.gpu_id),
            "return_code": int(rc),
            "elapsed_s": float(elapsed_s),
            "out_dir": job.out_dir,
            "runner_log": a.log_path,
            "requested_recon_type": "rmse",
            "active_recon_type": str(active_recon or ""),
            "requested_eval_mode": "rmse",
            "active_eval_mode": str(active_eval_mode or ""),
            "requested_round_robin": bool(rr_enabled),
            "active_round_robin": bool(active_rr) if active_rr is not None else "",
            "requested_early_stop": bool(early_stop_enabled),
            "active_early_stop": bool(active_es) if active_es is not None else "",
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
        }
        mrow["status"] = "ok" if (rc == 0 and ber_rows) else ("run_failed" if rc != 0 else "missing_eval")
        run_manifest.append(mrow)

        # Save per-ber rows
        for r in ber_rows:
            b = int(r.get("ber", 0))
            rb = robust.get(b, {})
            per_ber_rows_all.append(
                {
                    "run_name": job.run_name,
                    "config": job.config_name,
                    "seed": int(job.seed),
                    "is_aoo": bool(job.is_aoo),
                    "gpu_id": str(a.gpu_id),
                    "ber": b,
                    "n_eval": int(r.get("n_eval", 0)),
                    "mean_rmse": float(r.get("mean_rmse", float("nan"))),
                    "std_rmse": float(r.get("std_rmse", float("nan"))),
                    "min_rmse": float(r.get("min_rmse", float("nan"))),
                    "max_rmse": float(r.get("max_rmse", float("nan"))),
                    "trimmed_mean_rmse": float(rb.get("trimmed_mean_rmse", float("nan"))),
                    "q75_rmse": float(rb.get("q75_rmse", float("nan"))),
                    "n_files_for_robust": int(rb.get("n_files", 0)),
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
                runner_py=runner_py,
                python_exe=sys.executable,
                job=job,
                gpu_id=gid,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                eval_n_per_ber=int(args.eval_n_per_ber),
                rr_enabled=bool(rr_enabled),
                early_stop_enabled=bool(early_stop_enabled),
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
                        "is_aoo": bool(aj.job.is_aoo),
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

    # ------------------------------------------------------------------
    # Write global summaries
    # ------------------------------------------------------------------
    manifest_csv = os.path.join(out_root_abs, "gnnenc_run_manifest.csv")
    per_ber_csv = os.path.join(out_root_abs, "gnnenc_summary_per_ber_runs.csv")
    overall_csv = os.path.join(out_root_abs, "gnnenc_summary_overall.csv")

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
            keys = [
                "run_name", "config", "seed", "is_aoo", "gpu_id",
                "ber", "n_eval", "mean_rmse", "std_rmse", "min_rmse", "max_rmse",
                "trimmed_mean_rmse", "q75_rmse", "n_files_for_robust",
            ]
            with open(per_ber_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in sorted(per_ber_rows_all, key=lambda x: (x["config"], x["run_name"], x["ber"])):
                    w.writerow(r)
    except Exception as e:
        print(f"[WARN] Failed writing {per_ber_csv}: {e}")

    try:
        if pd is not None and run_manifest:
            mf = pd.DataFrame(run_manifest)
            if "overall_rmse_mean_across_bers" in mf.columns:
                mf["overall_rmse_mean_across_bers"] = pd.to_numeric(mf["overall_rmse_mean_across_bers"], errors="coerce")
                og = mf.groupby(["config", "is_aoo"], dropna=False)["overall_rmse_mean_across_bers"].agg(
                    n="count", mean="mean", std="std", min="min", max="max"
                ).reset_index()
                og.to_csv(overall_csv, index=False)
    except Exception as e:
        print(f"[WARN] Failed writing {overall_csv}: {e}")

    total_time = time.time() - t0
    print()
    print("=" * 90)
    print("[DONE] GNN encoder sweep complete!")
    print("=" * 90)
    print(f"Results saved to: {out_root_abs}")
    print(f"Manifest: {manifest_csv}")
    print(f"Per-run per-BER: {per_ber_csv}")
    if os.path.isfile(overall_csv):
        print(f"Aggregated overall: {overall_csv}")
    print(f"Total time: {total_time/60.0:.1f} min ({total_time/3600.0:.2f} hr)")
    print()

    ok_loss = 0
    ok_eval = 0
    ok_rr = 0
    ok_es = 0
    for r in run_manifest:
        if str(r.get("active_recon_type", "")).strip().lower() == "rmse":
            ok_loss += 1
        if str(r.get("active_eval_mode", "")).strip().lower() == "rmse":
            ok_eval += 1
        if bool(r.get("active_round_robin", False)) is True:
            ok_rr += 1
        if bool(r.get("requested_early_stop", False)) == bool(r.get("active_early_stop", False)):
            ok_es += 1

    print("=" * 90)
    print("=== Verification (via effective_config.json) ===")
    print("=" * 90)
    print(f"✓ loss.recon_type == rmse          : {ok_loss}/{len(run_manifest)} runs")
    print(f"✓ eval_mode indicates rmse         : {ok_eval}/{len(run_manifest)} runs")
    print(f"✓ round_robin enabled              : {ok_rr}/{len(run_manifest)} runs")
    print(f"✓ early_stop matches request       : {ok_es}/{len(run_manifest)} runs")
    print("=" * 90)


if __name__ == "__main__":
    main()