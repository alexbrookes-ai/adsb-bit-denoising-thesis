#!/usr/bin/env python3
"""
experiments/exp1_run_gnn_encoders.py
----------------------------------------------------------------------
Exp1: GNN encoder variant sweep (exp_runner.py orchestrator wrapper)

CRITICAL BEHAVIOR (UPDATED 2026-01-26):
- ALWAYS uses experiments/exp_runner.py (subprocess per run).
- Round-robin training is DEFAULT ON (disable with --no_round_robin).
- Forces ABSOLUTE data dirs and runner cwd=REPO_ROOT.
- Forces output under <out_root>/<run_name>.
- Forces fixed-epoch story:
    * NO curriculum
    * NO early stopping
    * NO LR plateau
- Forces bitexp loss everywhere:
    loss.recon_type = "bce_ieee_bitexp"
    loss.ieee_bit_weights_32 = <32-length vector>
- Forces evaluation metric to RMSE everywhere (stratified per BER).
- Avoids terminal overflow:
    streams runner stdout/stderr to <out_dir>/runner_stdout.log
    prints an optional TTY dashboard periodically.

Notes:
- This wrapper does NOT depend on parsing runner stdout for metrics. It reads:
    <out_dir>/eval_per_ber.csv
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

# These are the GNN encoder variant configs you showed in your logs:
AOA_GNN_ENCODER_CONFIGS = [
    "exp1_gnn_w8_base.yaml",
    "exp1_gnn_w8_attn.yaml",
    "exp1_gnn_sef_base.yaml",
    "exp1_gnn_sef_attn.yaml",
]

# Optional AoO stage configs (if you have *_aoo versions, list them here).
# If you do not have separate AoO yaml files, this stage can remain empty.
AOO_GNN_ENCODER_CONFIGS = []  # e.g., ["exp1_gnn_w8_attn.yaml", ...] if you want *_aoo runs

# Dataset layout defaults (used only as fallback if CLI dirs not provided)
FORCED_CLEAN_DIR_REL = os.path.join("data", "datasets", "lla_u32_v1")   # dataset root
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
    if os.path.isdir(forced_clean) and os.path.isdir(forced_noise):
        return forced_clean, forced_noise
    # fallback: best-effort from base.yaml
    return forced_clean, forced_noise


def _make_ieee32_bitexp_weights(base: float, normalize: str = "mean1") -> List[float]:
    """
    IEEE-754 float32 bit layout:
      idx 0: sign
      idx 1..8: exponent (MSB..LSB)
      idx 9..31: mantissa (MSB..LSB)
    Weights increase exponentially with "significance".
    """
    b = float(base)
    if not np.isfinite(b) or b <= 1.0:
        raise ValueError(f"--bit_exp_base must be > 1.0; got {base}")

    w = np.ones((32,), dtype=np.float32)

    # Mantissa (23 bits): idx 9..31 (MSB at 9, LSB at 31)
    for pwr, idx in enumerate(range(31, 8, -1)):  # 31..9
        w[idx] = b ** float(pwr)

    # Exponent (8 bits): idx 1..8 (MSB at 1, LSB at 8)
    for pwr, idx in enumerate(range(8, 0, -1)):  # 8..1
        w[idx] = b ** float(23 + pwr)

    # Sign bit
    w[0] = b ** float(31)

    if str(normalize).lower() == "mean1":
        w = w / (float(w.mean()) + 1e-8)

    return w.astype(np.float32).tolist()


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

    # legacy/top-level mirrors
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

    # legacy/top-level mirrors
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

    # Read rows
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

    # Column picks (be forgiving)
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

    # Group per BER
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

        # q75
        qv = float(np.quantile(arr_sorted, q))

        # trimmed mean
        k = int(math.floor(trim_pct * n))
        if n - 2 * k <= 0:
            tm = float(np.mean(arr_sorted))  # fallback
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
    bit_exp_base: float,
    ao_k: Optional[int] = None,
    ao_stride: Optional[int] = None,
) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)

    # ---------------- Loss: FORCE bitexp everywhere ----------------
    bitexp_w = _make_ieee32_bitexp_weights(base=float(bit_exp_base), normalize="mean1")
    ov["loss"] = {
        "recon_type": "bce_ieee_bitexp",
        "ieee_weighted_scope": "all",
        "ieee_bit_weights_32": bitexp_w,
        "bit_exp_base": float(bit_exp_base),
        "bit_exp_normalize": "mean1",
    }

    # ---------------- Paths: FORCE absolute dirs + output locations ----------------
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs_dataset_root),  # dataset root (lla_u32_v1)
        "noise_dir": str(noise_dir_abs),
    }

    # top-level mirrors (different modules read different keys)
    ov["output_dir"] = str(out_dir_abs)
    ov["clean_dir"] = str(clean_dir_abs_dataset_root)
    ov["noise_dir"] = str(noise_dir_abs)
    ov["train_noise_dir"] = str(noise_dir_abs)

    ov["data"] = {
        "clean_dir": str(clean_dir_abs_dataset_root),
        "noise_dir": str(noise_dir_abs),
        "train_noise_dir": str(noise_dir_abs),
    }

    # ---------------- Disable curriculum / ES / LR plateau ----------------
    ov["train_curriculum"] = {"enabled": False, "per_epoch": False}
    ov["curriculum"] = {"enabled": False, "per_epoch": False}
    ov["early_stop"] = {"enabled": False}
    ov["lr_plateau"] = {"enabled": False}

    # ---------------- Training controls ----------------
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "train_bers": [int(b) for b in bers],
        "mode": "round_robin" if rr_enabled else "standard",
        "round_robin": {
            "enabled": bool(rr_enabled),
            # helpful for named-input models (GNN: x_in, adj_in)
            "yield_named_inputs": True,
            "input_name_x": "x_in",
            "input_name_adj": "adj_in",
        },
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)

    # RR trainer should control balancing/streaming; keep explicit:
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
        "--no_early_stop",  # force fixed-epoch story (runner default is ES on)
        "--eval_n_per_ber",
        str(int(eval_n_per_ber)),
    ]

    cmd += ["--batch_size", str(int(batch_size))]
    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]

    # RR: default ON (we also set it in config override, but enforce via flag)
    if rr_enabled:
        cmd += ["--round_robin"]

    # Optional AoO flags (safe even if ignored in some versions; exp_runner supports these)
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

    # Data dirs (ABSOLUTE enforced; if omitted we try forced defaults)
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

    # Bitexp base
    ap.add_argument("--bit_exp_base", type=float, default=1.10)

    # AoO stage toggles
    ap.add_argument("--skip_aoo", action="store_true", help="Skip AoO stage (default recommended for GNN encoder sweep).")

    ap.add_argument("--trim_pct", type=float, default=0.10, help="Symmetric trim fraction for trimmed RMSE (per BER).")
    ap.add_argument("--q75", type=float, default=0.75, help="Quantile for q75 RMSE (per BER).")

    # Multi-GPU scheduling
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="TTY dashboard refresh seconds.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job.")
    ap.add_argument("--dry_run", action="store_true", help="Write overrides + print plan, but do not execute.")
    ap.add_argument("--clean_results", action="store_true", help="rm -rf <out_root>/<run_name> before running jobs.")

    args = ap.parse_args()

    # Deprecation handling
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

    # Training BERs
    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    rr_enabled = not bool(args.no_round_robin)

    # Data dirs: force ABSOLUTE, prefer CLI; else forced fallback
    fallback_clean, fallback_noise = _forced_dirs_abs_or_fallback()

    noise_dir_abs = os.path.abspath(args.noise_dir) if args.noise_dir else os.path.abspath(fallback_noise)
    clean_dir_abs = os.path.abspath(args.clean_dir) if args.clean_dir else os.path.abspath(fallback_clean)

    # If user passed clean_csv, also keep dataset root for config (some code expects dataset root)
    clean_dir_for_pairing = _canonical_clean_dir(clean_dir_abs)
    clean_dir_dataset_root_abs = _dataset_root_from_clean_dir(clean_dir_abs)

    if not os.path.isdir(noise_dir_abs) or not os.path.isdir(clean_dir_for_pairing):
        print("[WARN] You did not pass --noise_dir and/or --clean_dir, or they don't exist.")
        print(f"       noise_dir_abs={noise_dir_abs} exists={os.path.isdir(noise_dir_abs)}")
        print(f"       clean_dir_abs={clean_dir_abs} exists={os.path.isdir(clean_dir_abs)}")
        print(f"       clean_dir_for_pairing={clean_dir_for_pairing} exists={os.path.isdir(clean_dir_for_pairing)}")

    # AoO stride default from base receptive_field (if used)
    base_cfg = load_yaml(base_yaml) or {}
    base_rf = int(base_cfg.get("receptive_field", 33))
    default_ao_stride = int(base_rf)

    # GPU list
    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip() != ""]
    if not gpu_ids:
        gpu_ids = ["0"]

    # ------------------------------------------------------------------
    # Plan jobs (AoA: GNN encoder variants; AoO optional)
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
                    # avoid shutil import: use subprocess for parity with your environment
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
                bit_exp_base=float(args.bit_exp_base),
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

    # AoA stage (main)
    for cn in AOA_GNN_ENCODER_CONFIGS:
        _add_jobs_for_config(cn, is_aoo=False)

    # AoO stage (optional)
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
    print(f"Epochs: {int(args.epochs)} | Batch: {int(args.batch_size)} | Max windows: {int(args.max_train_windows)}")
    print(f"Eval n/BER: {int(args.eval_n_per_ber)}")
    print(f"Repeats: {int(args.repeats)} | Base seed: {int(args.seed_base)}")
    print()
    print(f"out_root: {out_root_abs}")
    print(f"FORCED noise_dir: {noise_dir_abs}")
    print(f"FORCED clean_dir (dataset root): {clean_dir_dataset_root_abs}")
    print(f"FORCED clean_dir (pairing):      {clean_dir_for_pairing}")
    print()
    print(f"RR default: {'ON' if rr_enabled else 'OFF'}")
    print(f"Loss: bce_ieee_bitexp (bit_exp_base={float(args.bit_exp_base)})")
    print(f"Eval: RMSE stratified per BER (train_bers={bers})")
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
    # Scheduler loop (multi-GPU)
    # ------------------------------------------------------------------
    pending: List[Job] = list(jobs)
    active: Dict[str, ActiveJob] = {}  # gpu_id -> ActiveJob
    completed: int = 0

    t0 = time.time()
    last_refresh = 0.0
    refresh_s = max(5, int(args.refresh_s))
    tail_lines = max(5, int(args.tail_lines))

    # Results accumulation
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
                print(f"[GPU {gid}] pid={a.proc.pid}  run={aj.run_name}  elapsed_min={st/60.0:.1f}  rc={rc if rc is not None else 'RUN'}")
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
            "requested_recon_type": "bce_ieee_bitexp",
            "active_recon_type": str(active_recon or ""),
            "requested_eval_mode": "rmse",
            "active_eval_mode": str(active_eval_mode or ""),
            "requested_round_robin": bool(rr_enabled),
            "active_round_robin": bool(active_rr) if active_rr is not None else "",
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
        }
        mrow["status"] = "ok" if (rc == 0 and ber_rows) else ("run_failed" if rc != 0 else "missing_eval")
        run_manifest.append(mrow)

        # Save per-ber rows
        rb = robust.get(int(r.get("ber", 0)), {})
        per_ber_rows_all.append(
            {
                "run_name": job.run_name,
                "config": job.config_name,
                "seed": int(job.seed),
                "is_aoo": bool(job.is_aoo),
                "gpu_id": str(a.gpu_id),
                "ber": int(r.get("ber", 0)),
                "n_eval": int(r.get("n_eval", 0)),
                "mean_rmse": float(r.get("mean_rmse", float("nan"))),
                "std_rmse": float(r.get("std_rmse", float("nan"))),
                "min_rmse": float(r.get("min_rmse", float("nan"))),
                "max_rmse": float(r.get("max_rmse", float("nan"))),

                # NEW (robust stats computed from eval_per_file.csv)
                "trimmed_mean_rmse": float(rb.get("trimmed_mean_rmse", float("nan"))),
                "q75_rmse": float(rb.get("q75_rmse", float("nan"))),
                "n_files_for_robust": int(rb.get("n_files", 0)),
            }
        )

        completed += 1

    # Main scheduling loop
    while pending or active:
        # Fill free GPU slots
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
            )
            active[gid] = aj

        # Refresh dashboard periodically
        now = time.time()
        if sys.stdout.isatty() and (now - last_refresh) >= float(refresh_s):
            last_refresh = now
            _refresh_dashboard()

        # Poll for completions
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

    # Final dashboard
    if sys.stdout.isatty():
        _refresh_dashboard()

    # ------------------------------------------------------------------
    # Write global summaries
    # ------------------------------------------------------------------
    manifest_csv = os.path.join(out_root_abs, "gnnenc_run_manifest.csv")
    per_ber_csv = os.path.join(out_root_abs, "gnnenc_summary_per_ber_runs.csv")
    overall_csv = os.path.join(out_root_abs, "gnnenc_summary_overall.csv")

    # Manifest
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

    # Per-ber runs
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

    # Overall aggregation (optional, pandas)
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

    # Verification summary (lightweight)
    ok_loss = 0
    ok_eval = 0
    ok_rr = 0
    for r in run_manifest:
        if str(r.get("active_recon_type", "")).lower() == "bce_ieee_bitexp":
            ok_loss += 1
        if str(r.get("active_eval_mode", "")).lower() == "rmse":
            ok_eval += 1
        if bool(r.get("active_round_robin", False)) is True:
            ok_rr += 1

    print("=" * 90)
    print("=== Verification (via effective_config.json) ===")
    print("=" * 90)
    print(f"✓ loss.recon_type == bce_ieee_bitexp : {ok_loss}/{len(run_manifest)} runs")
    print(f"✓ eval_mode indicates rmse           : {ok_eval}/{len(run_manifest)} runs")
    print(f"✓ round_robin enabled                : {ok_rr}/{len(run_manifest)} runs")
    print("=" * 90)


if __name__ == "__main__":
    main()