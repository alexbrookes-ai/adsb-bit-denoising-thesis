#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py
----------------------------------------------------------------------
Exp1: AoA/AoO encoder variants (Exp0-style orchestrator, UPDATED 2026-01-23)

What this drop-in does:
- Uses experiments/exp_runner.py as a subprocess per run (process isolation).
- Forces ABSOLUTE data dirs + runner cwd=REPO_ROOT.
- Forces output under <out_root>/<run_name> (no accidental writes to exp0/exp2).
- Forces NO curriculum, NO early stopping, NO LR plateau (fixed-epoch story).
- Forces round-robin training (as defined in newer pipeline) by default.
- Forces bitexp loss everywhere:
    loss.recon_type = "bce_ieee_bitexp"
    loss.ieee_bit_weights_32 = <32-length vector>
- Forces evaluation metric to RMSE everywhere (stratified per BER).
- Avoids terminal overflow:
    streams runner stdout/stderr to <out_dir>/runner_stdout.log
    prints a compact multi-GPU dashboard periodically.

Two-GPU plan:
- Runs two FULL runs in parallel (train+eval end-to-end), pinned via CUDA_VISIBLE_DEVICES.
- Default: --gpus "0,1"
- Set --gpus "0" to run single GPU.

Usage (example):
  rm -rf results/exp1 && \
  TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
  python3 experiments/exp1_run_aoa_aoo.py \
    --repeats 1 --epochs 30 --batch_size 32 --max_train_windows 256 \
    --eval_n_per_ber 100 --gpus 0,1

Notes:
- This wrapper intentionally avoids parsing runner stdout for metrics. It reads:
    <out_dir>/eval_per_ber.csv
    <out_dir>/effective_config.json
- Unknown override keys are harmless; redundancy improves robustness across repo versions.
----------------------------------------------------------------------
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import csv
import copy
import argparse
import subprocess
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
    raise RuntimeError("numpy is required for exp1_run_aoa_aoo.py") from e

try:
    import pandas as pd
except Exception:
    pd = None

# Reuse YAML utilities from exp1_run (stable helpers in your repo)
from experiments.exp1_run import load_yaml, deep_update, ensure_dirs

# ----------------------------------------------------------------------
# Defaults / Config lists
# ----------------------------------------------------------------------
CFG_DIR_DEFAULT = os.path.join(EXP_DIR, "configs")

DEFAULT_CONFIGS = [
    "exp1_cnn.yaml",
    "exp1_gnn.yaml",
    "exp1_cnn_attn.yaml",
    "exp1_gnn_attn.yaml",
]

ATTN_CONFIGS = [
    "exp1_cnn_attn.yaml",
    "exp1_gnn_attn.yaml",
]

# Match your NPZ dataset layout (force if present)
FORCED_CLEAN_DIR_REL = os.path.join("data", "datasets", "lla_u32_v1")   # dataset root
FORCED_NOISE_DIR_REL = os.path.join("data", "Train_Validation")


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _clear_screen() -> None:
    try:
        if sys.stdout.isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
    except Exception:
        pass


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _parse_csv_rows(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k: (v if v is not None else "") for k, v in r.items()})
    return rows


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
    """
    Return last n_lines from a text file, best-effort, without reading entire file.
    """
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
        # fallback: read last N lines normally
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


def _guess_dirs_from_cfg(cfg: dict) -> Tuple[str, str]:
    clean_dir = cfg.get("clean_dir") or (cfg.get("data", {}) or {}).get("clean_dir")
    noise_dir = (
        cfg.get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("noise_dir")
    )
    if not clean_dir:
        clean_dir = os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL)
    if not noise_dir:
        noise_dir = os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL)

    clean_dir = os.path.abspath(clean_dir)
    noise_dir = os.path.abspath(noise_dir)

    # If they passed dataset root, keep it; we will canonicalize for pairing separately.
    return clean_dir, noise_dir


def _forced_dirs_abs_or_fallback(cfg: dict) -> Tuple[str, str]:
    forced_clean = os.path.abspath(os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL))
    forced_noise = os.path.abspath(os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL))
    if os.path.isdir(forced_clean) and os.path.isdir(forced_noise):
        return forced_clean, forced_noise
    return _guess_dirs_from_cfg(cfg)


def _read_effective_recon_type(out_dir: str) -> str:
    p = os.path.join(out_dir, "effective_config.json")
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        loss = cfg.get("loss", {}) or {}
        rt = loss.get("recon_type", "")
        return str(rt) if rt is not None else ""
    except Exception:
        return ""


def _read_effective_eval_mode(out_dir: str) -> str:
    p = os.path.join(out_dir, "effective_config.json")
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        ev = cfg.get("evaluation", {}) or {}
        # try common keys
        for k in ("eval_mode", "metric_mode", "mode"):
            v = ev.get(k, None)
            if isinstance(v, str) and v.strip():
                return v.strip()
        # top-level mirrors
        for k in ("eval_mode", "metric_mode", "force_rmse"):
            v = cfg.get(k, None)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    except Exception:
        return ""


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

        # Uniform metric enforcement
        ov["evaluation"]["eval_mode"] = "rmse"
        ov["evaluation"]["metric_mode"] = "rmse"
        ov["evaluation"]["force_rmse"] = True

    # legacy/top-level mirrors
    ov["eval_use_stratified"] = True
    ov["eval_mode"] = "rmse"
    ov["metric_mode"] = "rmse"
    ov["force_rmse"] = True


def _parse_eval_per_ber_rmse(eval_per_ber_csv: str) -> Tuple[List[Dict[str, Any]], float]:
    """
    Parse eval_per_ber.csv and return:
      - per-ber rows with keys: ber, n_eval, mean_rmse, std_rmse, min_rmse, max_rmse
      - overall scalar rmse (equal-weighted mean across BER rows)
    """
    if not os.path.isfile(eval_per_ber_csv):
        return [], float("nan")

    rows: List[Dict[str, Any]] = []

    try:
        if pd is not None:
            df = pd.read_csv(eval_per_ber_csv)
            if df is None or df.empty:
                return [], float("nan")

            # Prefer current schema: mean_rmse/std_rmse
            cols = set(df.columns)

            # normalize a few possibilities
            def _colpick(cands: List[str]) -> Optional[str]:
                for c in cands:
                    if c in cols:
                        return c
                return None

            ber_col = _colpick(["ber", "BER"])
            if ber_col is None:
                return [], float("nan")

            mean_col = _colpick(["mean_rmse", "rmse_model_mean", "rmse_mu_mean", "rmse_mean", "rmse"])
            std_col = _colpick(["std_rmse", "rmse_model_std", "rmse_mu_std", "rmse_std", "std"])
            n_col = _colpick(["n", "count", "count_rmse", "n_eval"])
            min_col = _colpick(["min", "rmse_min"])
            max_col = _colpick(["max", "rmse_max"])

            for _, r in df.iterrows():
                ber = _to_int(r.get(ber_col, None))
                n_eval = _to_int(r.get(n_col, 0), default=0) if n_col else 0
                mean_rmse = _to_float(r.get(mean_col, None)) if mean_col else float("nan")
                std_rmse = _to_float(r.get(std_col, None)) if std_col else float("nan")
                min_rmse = _to_float(r.get(min_col, None)) if min_col else float("nan")
                max_rmse = _to_float(r.get(max_col, None)) if max_col else float("nan")

                rows.append(
                    {
                        "ber": ber,
                        "n_eval": n_eval,
                        "mean_rmse": mean_rmse,
                        "std_rmse": std_rmse,
                        "min_rmse": min_rmse,
                        "max_rmse": max_rmse,
                    }
                )

        else:
            raw = _parse_csv_rows(eval_per_ber_csv)
            if not raw:
                return [], float("nan")

            # Attempt to detect columns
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

        # Overall scalar = equal-weighted mean across BER rows with finite mean_rmse
        v = [float(r["mean_rmse"]) for r in rows if math.isfinite(float(r.get("mean_rmse", float("nan"))))]
        overall = float(np.mean(v)) if v else float("nan")
        return rows, overall

    except Exception as e:
        print(f"[WARN] Failed parsing {eval_per_ber_csv}: {e}")
        return [], float("nan")


# ----------------------------------------------------------------------
# Runner flag detection (optional: only used for AoO flags)
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Override construction
# ----------------------------------------------------------------------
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

    # ---------------- Paths: FORCE under exp1 out_root ----------------
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs_dataset_root),  # dataset root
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

    # ---------------- Disable curriculum / ES / LR plateau ----------------
    ov["train_curriculum"] = {"enabled": False, "per_epoch": False}
    ov["curriculum"] = {"enabled": False, "per_epoch": False}
    ov["early_stop"] = {"enabled": False}
    ov["lr_plateau"] = {"enabled": False}

    # ---------------- Training controls ----------------
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "balance_ber": True,
        "train_bers": [int(b) for b in bers],
        "mode": "round_robin" if rr_enabled else "standard",
        "round_robin": {
            "enabled": bool(rr_enabled),
            # naming used in your newer pipeline
            "yield_named_inputs": True,
            "input_name_x": "x_in",
            "input_name_adj": "adj_in",
        },
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)

    ov["training"] = tr

    # legacy/top-level mirrors
    ov["epochs"] = int(epochs)
    ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)

    # Balanced per-epoch BER sequence (harmless if unused)
    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    # ---------------- Evaluation: FORCE RMSE + stratified ----------------
    _apply_rmse_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # ---------------- Center-only semantics (window-in -> center-out) ----------------
    _apply_center_only_task_semantics(ov)

    # ---------------- AoO knobs (harmless mirrors + likely consumed keys) ----------------
    if ao_k is not None:
        ov["ao_k"] = int(ao_k)
        ov.setdefault("superwindow", {})
        if isinstance(ov["superwindow"], dict):
            ov["superwindow"]["ao_k"] = int(ao_k)
        ov.setdefault("data", {})
        if isinstance(ov["data"], dict):
            ov["data"]["ao_k"] = int(ao_k)

    if ao_stride is not None:
        ov["ao_stride"] = int(ao_stride)
        ov.setdefault("superwindow", {})
        if isinstance(ov["superwindow"], dict):
            ov["superwindow"]["ao_stride"] = int(ao_stride)
        ov.setdefault("data", {})
        if isinstance(ov["data"], dict):
            ov["data"]["ao_stride"] = int(ao_stride)

    return ov


# ----------------------------------------------------------------------
# Job scheduler (multi-GPU)
# ----------------------------------------------------------------------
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
    ri: RunnerInfo,
    job: Job,
    gpu_id: str,
    epochs: int,
    batch_size: int,
    max_train_windows: Optional[int],
    eval_n_per_ber: int,
    extra_env: Optional[Dict[str, str]] = None,
) -> ActiveJob:
    """
    Launch exp_runner for one job, redirecting output to runner_stdout.log.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})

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
        "--no_early_stop",
        "--eval_n_per_ber",
        str(int(eval_n_per_ber)),
    ]
    cmd += ["--batch_size", str(int(batch_size))]
    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]

    # AoO flags only if runner supports them (safe)
    if job.is_aoo:
        if job.ao_k is not None and _runner_supports(ri, "--ao_k"):
            cmd += ["--ao_k", str(int(job.ao_k))]
        if job.ao_stride is not None and _runner_supports(ri, "--ao_stride"):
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

    # NOTE: we intentionally keep lf open via Popen; close when job finishes.
    return ActiveJob(job=job, gpu_id=str(gpu_id), proc=p, start_ts=time.time(), log_path=log_path)


def _close_proc_output(active: ActiveJob) -> None:
    """
    Close the redirected stdout file handle if still open.
    In Python's subprocess, when stdout is a file object, it is not managed by Popen
    after return; we can safely close via proc.stdout only if it was PIPE.
    Here we opened it ourselves, but we no longer have direct handle.
    Best-effort: no-op. (File handle will close on process exit in OS.)
    """
    # We cannot reliably close the file handle without keeping the handle reference.
    # This is acceptable; OS will close on exit. We keep logs small via tailing.
    return


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Exp1 AoA/AoO orchestrator (Exp0-style, 2-GPU parallel).")

    ap.add_argument("--configs_dir", default=CFG_DIR_DEFAULT, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--runner", default=os.path.join("experiments", "exp_runner.py"), help="Path to exp_runner.py")
    ap.add_argument("--out_root", default=os.path.join("results", "exp1"), help="Output root for exp1 runs")

    # Training params
    ap.add_argument("--epochs", type=int, default=30, help="Training epochs (fixed) (default: 30)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    ap.add_argument("--max_train_windows", type=int, default=256, help="Max training windows (default: 256)")

    # Eval
    ap.add_argument("--eval_n_per_ber", type=int, default=100, help="Stratified eval windows per BER (default: 100)")
    ap.add_argument("--train_bers", type=str, default="10,20,30,40", help="Comma-separated training BERs.")

    # Round robin (default ON, like exp0)
    ap.add_argument("--no_round_robin", action="store_true", help="Disable round-robin training. Default: enabled.")

    # AoO settings
    ap.add_argument("--ao_k", type=int, default=4, help="Superwindow count for AoO (default: 4)")
    ap.add_argument("--ao_stride", type=int, default=None, help="Superwindow stride for AoO (default: base receptive_field)")

    # Repeats / seed base
    ap.add_argument("--repeats", type=int, default=1, help="Independent repeats per model (default: 1)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; seed = seed_base + rep (default: 1337)")

    # Loss: bitexp base
    ap.add_argument("--bit_exp_base", type=float, default=1.10, help="Bitexp base (>1.0), default 1.10")

    # Stages
    ap.add_argument("--skip_aoa", action="store_true", help="Skip AoA stage")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip AoO stage")

    # Multi-GPU
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="Dashboard refresh seconds (TTY only). Default 120.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job in refresh. Default 40.")
    ap.add_argument("--dry_run", action="store_true", help="Create overrides and print plan, but do not execute.")

    args = ap.parse_args()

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

    # Load base.yaml (for receptive_field default)
    base_cfg = load_yaml(base_yaml) or {}
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = int(args.ao_stride) if args.ao_stride is not None else int(base_rf)

    # GPU list
    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip() != ""]
    if not gpu_ids:
        gpu_ids = ["0"]
    rr_enabled = not bool(args.no_round_robin)

    # Training BERs
    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    # Runner info (only used for optional AoO flags)
    ri = _get_runner_info(runner_py, sys.executable)

    # Load each config + base.yaml merged (for dir inference fallback)
    # We also force NPZ dirs if present (matches exp0 approach)
    # We'll use exp1_cnn.yaml for inference fallback, but forced dirs dominate.
    sample_cfg_path = os.path.join(configs_dir, DEFAULT_CONFIGS[0])
    if not os.path.isfile(sample_cfg_path):
        raise FileNotFoundError(f"Missing expected config: {sample_cfg_path}")
    cfg0 = load_yaml(sample_cfg_path) or {}
    cfg0 = deep_update(load_yaml(base_yaml) or {}, cfg0)

    clean_dir_dataset_root_abs, noise_dir_abs = _forced_dirs_abs_or_fallback(cfg0)
    clean_dir_for_pairing = _canonical_clean_dir(clean_dir_dataset_root_abs)
    clean_dir_dataset_root_abs = _dataset_root_from_clean_dir(clean_dir_dataset_root_abs)

    if not os.path.isdir(clean_dir_dataset_root_abs):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir_dataset_root_abs}")
    if not os.path.isdir(noise_dir_abs):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir_abs}")

    # Plan jobs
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

            out_dir = os.path.abspath(os.path.join(out_root_abs, run_name))
            ensure_dirs(out_dir)

            override = _build_override_dict(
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
                ao_k=int(args.ao_k) if is_aoo else None,
                ao_stride=int(ao_stride) if is_aoo else None,
            )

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
                    is_aoo=bool(is_aoo),
                    ao_k=int(args.ao_k) if is_aoo else None,
                    ao_stride=int(ao_stride) if is_aoo else None,
                )
            )

    if not bool(args.skip_aoa):
        for cn in DEFAULT_CONFIGS:
            _add_jobs_for_config(cn, is_aoo=False)

    if not bool(args.skip_aoo):
        for cn in ATTN_CONFIGS:
            _add_jobs_for_config(cn, is_aoo=True)

    total_jobs = len(jobs)
    if total_jobs == 0:
        print("[INFO] No jobs to run (skip flags?). Exiting.")
        return

    # Print plan summary
    print("=" * 90)
    print("EXP1 (AoA/AoO) - Exp0-style orchestrator")
    print("=" * 90)
    print(f"[INFO] Runner: {ri.runner_path}")
    print(f"[INFO] GPUs: {gpu_ids} (parallel slots={len(gpu_ids)})")
    print(f"[INFO] out_root: {out_root_abs}")
    print(f"[INFO] FORCED clean_dir (dataset root): {clean_dir_dataset_root_abs}")
    print(f"[INFO] FORCED noise_dir: {noise_dir_abs}")
    print(f"[INFO] train_bers: {bers}")
    print(f"[INFO] epochs={int(args.epochs)} batch_size={int(args.batch_size)} max_train_windows={int(args.max_train_windows)}")
    print(f"[INFO] round_robin_enabled={bool(rr_enabled)}")
    print(f"[INFO] loss.recon_type=bce_ieee_bitexp bit_exp_base={float(args.bit_exp_base)}")
    print(f"[INFO] eval: stratified per BER, metric=RMSE, n_per_ber={int(args.eval_n_per_ber)}")
    print(f"[INFO] AoO: ao_k={int(args.ao_k)} ao_stride={int(ao_stride)} (only for *_aoo runs)")
    print(f"[INFO] total_runs={total_jobs}")
    print("=" * 90)
    print()

    if bool(args.dry_run):
        print("[DRY RUN] Overrides written. Jobs planned:")
        for j in jobs:
            print(f"  - {j.run_name:>20}  config={j.config_name:<18} seed={j.seed:<6} is_aoo={int(j.is_aoo)} out={j.out_dir}")
        return

    # Scheduler state
    pending: List[Job] = list(jobs)
    active: Dict[str, ActiveJob] = {}  # gpu_id -> ActiveJob
    completed: int = 0

    # Results accumulation
    run_manifest: List[Dict[str, Any]] = []
    per_ber_rows_all: List[Dict[str, Any]] = []

    t0 = time.time()
    last_refresh = 0.0
    refresh_s = max(5, int(args.refresh_s))
    tail_lines = max(5, int(args.tail_lines))

    def _refresh_dashboard() -> None:
        if not sys.stdout.isatty():
            return
        _clear_screen()
        elapsed = time.time() - t0
        print("=" * 90)
        print("EXP1 RUN DASHBOARD")
        print("=" * 90)
        print(f"[TIME] elapsed_min={elapsed/60.0:.1f}   completed={completed}/{total_jobs}   pending={len(pending)}")
        print("-" * 90)

        # Show active slots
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
                if last:
                    print(f"         last: {last[:200]}")
                else:
                    print(f"         last: <no output yet>")

        print("-" * 90)
        # Optional tails (small)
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

        # Read eval results
        eval_per_ber = os.path.join(job.out_dir, "eval_per_ber.csv")
        ber_rows, overall_rmse = _parse_eval_per_ber_rmse(eval_per_ber)

        # Verify from effective_config.json
        active_recon = _read_effective_recon_type(job.out_dir)
        active_eval_mode = _read_effective_eval_mode(job.out_dir)

        # Manifest row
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
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
        }

        # Attach a small status flag
        mrow["status"] = "ok" if (rc == 0 and ber_rows) else ("run_failed" if rc != 0 else "missing_eval")

        run_manifest.append(mrow)

        # Save per-run summary CSV (handy local artifact)
        per_run_eval_csv = os.path.join(job.out_dir, "exp1_eval.csv")
        try:
            with open(per_run_eval_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "timestamp",
                        "run_name",
                        "config",
                        "seed",
                        "is_aoo",
                        "gpu_id",
                        "return_code",
                        "elapsed_s",
                        "out_dir",
                        "runner_log",
                        "status",
                        "requested_recon_type",
                        "active_recon_type",
                        "requested_eval_mode",
                        "active_eval_mode",
                        "overall_rmse_mean_across_bers",
                    ],
                )
                w.writeheader()
                w.writerow(mrow)
        except Exception as e:
            print(f"[WARN] Failed writing {per_run_eval_csv}: {e}")

        # Save per-ber rows
        for r in ber_rows:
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
                ri=ri,
                job=job,
                gpu_id=gid,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                eval_n_per_ber=int(args.eval_n_per_ber),
                extra_env=None,
            )
            active[gid] = aj

        # Refresh dashboard periodically
        now = time.time()
        if sys.stdout.isatty() and (now - last_refresh) >= float(refresh_s):
            last_refresh = now
            _refresh_dashboard()

        # Poll active jobs for completion
        finished_gids: List[str] = []
        for gid, aj in list(active.items()):
            rc = aj.proc.poll()
            if rc is not None:
                finished_gids.append(gid)

        for gid in finished_gids:
            aj = active.pop(gid)
            try:
                _finalize_job(aj)
            except Exception as e:
                # Still record failure in manifest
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
            finally:
                _close_proc_output(aj)

        # Avoid busy loop
        time.sleep(1.0)

    # Final dashboard
    if sys.stdout.isatty():
        _refresh_dashboard()

    # Write global summaries
    manifest_csv = os.path.join(out_root_abs, "exp1_run_manifest.csv")
    per_ber_csv = os.path.join(out_root_abs, "exp1_summary_per_ber_runs.csv")

    ensure_dirs(out_root_abs)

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
            ]
            with open(per_ber_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in sorted(per_ber_rows_all, key=lambda x: (x["config"], x["run_name"], x["ber"])):
                    w.writerow(r)
    except Exception as e:
        print(f"[WARN] Failed writing {per_ber_csv}: {e}")

    # Aggregate per (config, is_aoo, ber) across repeats
    agg_csv = os.path.join(out_root_abs, "exp1_summary_per_ber.csv")
    overall_csv = os.path.join(out_root_abs, "exp1_summary_overall.csv")

    try:
        if pd is not None and per_ber_rows_all:
            df = pd.DataFrame(per_ber_rows_all)
            # per-ber aggregation
            g = df.groupby(["config", "is_aoo", "ber"], dropna=False)["mean_rmse"].agg(
                n="count", mean="mean", std="std", min="min", max="max"
            ).reset_index()
            g.to_csv(agg_csv, index=False)

            # overall aggregation: equal-weighted mean across BER means per run, then across repeats
            if run_manifest:
                mf = pd.DataFrame(run_manifest)
                if "overall_rmse_mean_across_bers" in mf.columns:
                    mf["overall_rmse_mean_across_bers"] = pd.to_numeric(
                        mf["overall_rmse_mean_across_bers"], errors="coerce"
                    )
                    og = mf.groupby(["config", "is_aoo"], dropna=False)["overall_rmse_mean_across_bers"].agg(
                        n="count", mean="mean", std="std", min="min", max="max"
                    ).reset_index()
                    og.to_csv(overall_csv, index=False)
        else:
            # CSV-only: skip aggregation if pandas unavailable
            pass
    except Exception as e:
        print(f"[WARN] Failed writing aggregated summaries: {e}")

    # Print completion
    total_time = time.time() - t0
    print()
    print("=" * 90)
    print("[DONE] Exp1 complete!")
    print("=" * 90)
    print(f"Results saved to: {out_root_abs}")
    print(f"Manifest: {manifest_csv}")
    print(f"Per-run per-BER: {per_ber_csv}")
    if os.path.isfile(agg_csv):
        print(f"Aggregated per-BER: {agg_csv}")
    if os.path.isfile(overall_csv):
        print(f"Aggregated overall: {overall_csv}")
    print(f"Total time: {total_time/60.0:.1f} min ({total_time/3600.0:.2f} hr)")
    print()

    # Lightweight verification summary
    ok_loss = 0
    ok_eval = 0
    for r in run_manifest:
        if str(r.get("active_recon_type", "")).lower() == "bce_ieee_bitexp":
            ok_loss += 1
        if str(r.get("active_eval_mode", "")).lower() == "rmse":
            ok_eval += 1

    print("=" * 90)
    print("=== Verification (via effective_config.json) ===")
    print("=" * 90)
    print(f"✓ loss.recon_type == bce_ieee_bitexp : {ok_loss}/{len(run_manifest)} runs")
    print(f"✓ eval_mode indicates rmse           : {ok_eval}/{len(run_manifest)} runs")
    print("=" * 90)


if __name__ == "__main__":
    main()
