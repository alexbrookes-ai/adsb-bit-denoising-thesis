#!/usr/bin/env python3
"""
experiments/exp1_run_xca_encoders.py
----------------------------------------------------------------------
Exp1: Cross-Attention encoder ablation sweep (Exp0-style orchestrator)

Encoders:
  1) xca_past_mlp
  2) xca_bidir_mlp
  3) xca_bidir_fuseattn_mlp

Behavior:
- Uses experiments/exp_runner.py as subprocess per run (process isolation)
- Forces ABSOLUTE data dirs + runner cwd=REPO_ROOT
- Forces output under <out_root>/<run_name>
- Forces RMSE loss + RMSE eval + stratified per BER
- Forces round-robin training by default (disable with --no_round_robin)
- Optional hard-mining (HM) training:
    --hard_mining enables HM and automatically disables round-robin (HM supersedes RR)
    Writes numeric HM fields into config_override.json (prevents warmup_steps=None crash)
    Mirrors HM flags to runner when supported
- Early stopping:
    --early_stop     force-enable via override
    --no_early_stop  force-disable via override + pass --no_early_stop to runner if supported
    --early_stop_patience / --early_stop_min_delta / --early_stop_monitor:
        writes early-stop hyperparams into config_override.json (and mirrors under training.early_stop)

Outputs:
  <out_root>/exp1_run_manifest.csv
  <out_root>/exp1_summary_per_ber_runs.csv
  <out_root>/exp1_summary_per_ber.csv (if pandas)
  <out_root>/exp1_summary_overall.csv (if pandas)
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

FORCED_CLEAN_DIR_REL = os.path.join("data", "datasets", "lla_u32_v1")
FORCED_NOISE_DIR_REL = os.path.join("data", "Train_Validation")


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
        clean_dir = os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL)
    if not noise_dir:
        noise_dir = os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL)
    return os.path.abspath(clean_dir), os.path.abspath(noise_dir)


def _forced_dirs_abs_or_fallback(cfg: dict) -> Tuple[str, str]:
    forced_clean = os.path.abspath(os.path.join(REPO_ROOT, FORCED_CLEAN_DIR_REL))
    forced_noise = os.path.abspath(os.path.join(REPO_ROOT, FORCED_NOISE_DIR_REL))
    if os.path.isdir(forced_clean) and os.path.isdir(forced_noise):
        return forced_clean, forced_noise
    return _guess_dirs_from_cfg(cfg)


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
    hard_mining_enabled: bool,
    hm_k_candidates: int,
    hm_n_selected: int,
    hm_turns_per_epoch: int,
    hm_hard_frac: float,
    hm_score_loss: str,
    hm_huber_delta: float,
    hm_ignore_top_frac: float,
    hm_warmup_steps: int,
    hm_turns_before_reload: int,
    force_early_stop: Optional[bool],
    # early stopping hyperparams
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

    # ---------------- Paths: FORCE under out_root ----------------
    ov["paths"] = {
        "out_root": str(out_root_abs),
        "output_dir": str(out_dir_abs),
        "clean_dir": str(clean_dir_abs_dataset_root),
        "noise_dir": str(noise_dir_abs),
    }
    ov["output_dir"] = str(out_dir_abs)
    ov["clean_dir"] = str(clean_dir_abs_dataset_root)
    ov["noise_dir"] = str(noise_dir_abs)
    ov["train_noise_dir"] = str(noise_dir_abs)
    ov["data"] = {
        "clean_dir": str(clean_dir_abs_dataset_root),
        "noise_dir": str(noise_dir_abs),
        "train_noise_dir": str(noise_dir_abs),
    }

    # ---------------- Training mode selection ----------------
    # HM supersedes RR (RR must be off when HM is on).
    rr_enabled = bool(rr_enabled and (not hard_mining_enabled))
    mode = "hard_mining" if hard_mining_enabled else ("round_robin" if rr_enabled else "standard")

    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        # HM performs selection; do not also attempt to "balance_ber" per epoch in the same way.
        "balance_ber": (False if hard_mining_enabled else True),
        "train_bers": [int(b) for b in bers],
        "mode": mode,
        "round_robin": {
            "enabled": bool(rr_enabled),
            "yield_named_inputs": True,
            "input_name_x": "x_in",
            "input_name_adj": "adj_in",
        },
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)
    ov["training"] = tr

    ov["epochs"] = int(epochs)
    ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)

    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    # ---------------- Hard-mining override block (numeric, never None) ----------------
    if hard_mining_enabled:
        ov["hard_mining"] = {
            "enabled": True,
            "k_candidates": int(hm_k_candidates),
            "n_selected": int(hm_n_selected),
            "turns_per_epoch": int(hm_turns_per_epoch),
            "hard_frac": float(hm_hard_frac),
            "score_loss": str(hm_score_loss),
            "huber_delta": float(hm_huber_delta),
            "ignore_top_frac": float(hm_ignore_top_frac),
            "warmup_steps": int(hm_warmup_steps),  # IMPORTANT: avoid None -> int(None) crash
            "turns_before_reload": int(hm_turns_before_reload),
        }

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

    return ov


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
    hard_mining_enabled: bool,
    hm_k_candidates: int,
    hm_n_selected: int,
    hm_turns_per_epoch: int,
    hm_hard_frac: float,
    hm_score_loss: str,
    hm_huber_delta: float,
    hm_ignore_top_frac: float,
    hm_warmup_steps: int,
    hm_turns_before_reload: int,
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

    # Mirror HM flags to runner when supported.
    # NOTE: override json already contains hard_mining block with numeric fields.
    if hard_mining_enabled and _runner_supports(ri, "--hard_mining"):
        cmd += [
            "--hard_mining",
        ]
        if _runner_supports(ri, "--hm_k_candidates"):
            cmd += ["--hm_k_candidates", str(int(hm_k_candidates))]
        if _runner_supports(ri, "--hm_n_selected"):
            cmd += ["--hm_n_selected", str(int(hm_n_selected))]
        if _runner_supports(ri, "--hm_turns_per_epoch"):
            cmd += ["--hm_turns_per_epoch", str(int(hm_turns_per_epoch))]
        if _runner_supports(ri, "--hm_hard_frac"):
            cmd += ["--hm_hard_frac", str(float(hm_hard_frac))]
        if _runner_supports(ri, "--hm_score_loss"):
            cmd += ["--hm_score_loss", str(hm_score_loss)]
        if _runner_supports(ri, "--hm_huber_delta"):
            cmd += ["--hm_huber_delta", str(float(hm_huber_delta))]
        if _runner_supports(ri, "--hm_ignore_top_frac"):
            cmd += ["--hm_ignore_top_frac", str(float(hm_ignore_top_frac))]
        if _runner_supports(ri, "--hm_warmup_steps"):
            cmd += ["--hm_warmup_steps", str(int(hm_warmup_steps))]
        if _runner_supports(ri, "--hm_turns_before_reload"):
            cmd += ["--hm_turns_before_reload", str(int(hm_turns_before_reload))]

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

    ap.add_argument("--no_round_robin", action="store_true", help="Disable round-robin training. Default: enabled (unless HM).")

    ap.add_argument("--early_stop", action="store_true", help="Force-enable early stopping via config_override.")
    ap.add_argument(
        "--no_early_stop",
        action="store_true",
        help="Force-disable early stopping via override (+ runner flag if supported).",
    )

    # Early stopping hyperparams (written into config_override.json)
    ap.add_argument(
        "--early_stop_patience",
        type=int,
        default=None,
        help="EarlyStopping patience (epochs). If set, overrides config.",
    )
    ap.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=None,
        help="EarlyStopping min_delta. If set, overrides config.",
    )
    ap.add_argument(
        "--early_stop_monitor",
        type=str,
        default=None,
        help="EarlyStopping monitor metric (e.g., val_reconstruction_loss). If set, overrides config.",
    )
    # Back-compat (some wrappers used this)
    ap.add_argument(
        "--early_stop_restore_best",
        action="store_true",
        help="(Compat) If set, ensures restore_best_weights=True in override.",
    )

    # Hard-mining (HM)
    ap.add_argument("--hard_mining", action="store_true", help="Enable hard-mining training mode (disables RR).")
    ap.add_argument("--hm_k_candidates", type=int, default=128)
    ap.add_argument("--hm_n_selected", type=int, default=32)
    ap.add_argument("--hm_turns_per_epoch", type=int, default=8)
    ap.add_argument("--hm_hard_frac", type=float, default=0.25)
    ap.add_argument("--hm_score_loss", type=str, default="huber", choices=["huber", "mse", "rmse"])
    ap.add_argument("--hm_huber_delta", type=float, default=1.0)
    ap.add_argument("--hm_ignore_top_frac", type=float, default=0.0)
    ap.add_argument("--hm_warmup_steps", type=int, default=0)  # IMPORTANT: numeric default (avoid None)
    ap.add_argument("--hm_turns_before_reload", type=int, default=1)  # IMPORTANT: numeric default (avoid None)

    ap.add_argument("--repeats", type=int, default=1, help="Independent repeats per model (default: 1)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; seed = seed_base + rep (default: 1337)")

    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="Dashboard refresh seconds (TTY only). Default 120.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job in refresh. Default 40.")
    ap.add_argument("--dry_run", action="store_true", help="Create overrides and print plan, but do not execute.")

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

    hm_enabled = bool(args.hard_mining)
    rr_enabled = (not bool(args.no_round_robin)) and (not hm_enabled)

    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    ri = _get_runner_info(runner_py, sys.executable)

    # Infer dirs from base+first config, then apply forced dirs if present
    sample_cfg_path = os.path.join(configs_dir, DEFAULT_CONFIGS[0])
    if not os.path.isfile(sample_cfg_path):
        raise FileNotFoundError(f"Missing expected config: {sample_cfg_path}")
    cfg0 = load_yaml(sample_cfg_path) or {}
    cfg0 = deep_update(load_yaml(base_yaml) or {}, cfg0)

    clean_dir_dataset_root_abs, noise_dir_abs = _forced_dirs_abs_or_fallback(cfg0)
    _ = _canonical_clean_dir(clean_dir_dataset_root_abs)
    clean_dir_dataset_root_abs = _dataset_root_from_clean_dir(clean_dir_dataset_root_abs)

    if not os.path.isdir(clean_dir_dataset_root_abs):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir_dataset_root_abs}")
    if not os.path.isdir(noise_dir_abs):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir_abs}")

    force_early_stop: Optional[bool] = None
    if bool(args.early_stop):
        force_early_stop = True
    elif bool(args.no_early_stop):
        force_early_stop = False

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
                clean_dir_abs_dataset_root=clean_dir_dataset_root_abs,
                noise_dir_abs=noise_dir_abs,
                seed=seed,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                bers=bers,
                eval_n_per_ber=int(args.eval_n_per_ber),
                rr_enabled=bool(rr_enabled),
                hard_mining_enabled=bool(hm_enabled),
                hm_k_candidates=int(args.hm_k_candidates),
                hm_n_selected=int(args.hm_n_selected),
                hm_turns_per_epoch=int(args.hm_turns_per_epoch),
                hm_hard_frac=float(args.hm_hard_frac),
                hm_score_loss=str(args.hm_score_loss),
                hm_huber_delta=float(args.hm_huber_delta),
                hm_ignore_top_frac=float(args.hm_ignore_top_frac),
                hm_warmup_steps=int(args.hm_warmup_steps),
                hm_turns_before_reload=int(args.hm_turns_before_reload),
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
    print(f"[INFO] FORCED clean_dir (dataset root): {clean_dir_dataset_root_abs}")
    print(f"[INFO] FORCED noise_dir: {noise_dir_abs}")
    print(f"[INFO] train_bers: {bers}")
    print(
        f"[INFO] epochs(max)={int(args.epochs)} batch_size={int(args.batch_size)} "
        f"max_train_windows={int(args.max_train_windows)}"
    )
    print(f"[INFO] hard_mining_enabled={bool(hm_enabled)}")
    if hm_enabled:
        print(
            "[INFO] hm:"
            f" K={int(args.hm_k_candidates)} N={int(args.hm_n_selected)} turns_per_epoch={int(args.hm_turns_per_epoch)}"
            f" hard_frac={float(args.hm_hard_frac)} score_loss={args.hm_score_loss}"
            f" warmup_steps={int(args.hm_warmup_steps)} turns_before_reload={int(args.hm_turns_before_reload)}"
        )
    print(f"[INFO] round_robin_enabled={bool(rr_enabled)}")
    print(f"[INFO] loss.recon_type=rmse (forced)")
    if force_early_stop is None:
        print("[INFO] early_stop: not forced by wrapper (runner/config decides)")
    else:
        print(f"[INFO] early_stop forced by wrapper: {force_early_stop}")
    if (
        args.early_stop_patience is not None
        or args.early_stop_min_delta is not None
        or (args.early_stop_monitor is not None and str(args.early_stop_monitor).strip())
    ):
        print(
            "[INFO] early_stop hyperparams (override): "
            f"patience={args.early_stop_patience} min_delta={args.early_stop_min_delta} "
            f"monitor={args.early_stop_monitor}"
        )
    print(f"[INFO] eval: stratified per BER, metric=RMSE, n_per_ber={int(args.eval_n_per_ber)}")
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
            "hard_mining_enabled": bool(hm_enabled),
            "early_stop_forced": (None if force_early_stop is None else bool(force_early_stop)),
            "early_stop_patience": (None if args.early_stop_patience is None else int(args.early_stop_patience)),
            "early_stop_min_delta": (None if args.early_stop_min_delta is None else float(args.early_stop_min_delta)),
            "early_stop_monitor": (None if args.early_stop_monitor is None else str(args.early_stop_monitor)),
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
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
                hard_mining_enabled=bool(hm_enabled),
                hm_k_candidates=int(args.hm_k_candidates),
                hm_n_selected=int(args.hm_n_selected),
                hm_turns_per_epoch=int(args.hm_turns_per_epoch),
                hm_hard_frac=float(args.hm_hard_frac),
                hm_score_loss=str(args.hm_score_loss),
                hm_huber_delta=float(args.hm_huber_delta),
                hm_ignore_top_frac=float(args.hm_ignore_top_frac),
                hm_warmup_steps=int(args.hm_warmup_steps),
                hm_turns_before_reload=int(args.hm_turns_before_reload),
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
    print(f"Total time: {total_time/60.0:.1f} min ({total_time/3600.0:.2f} hr)")
    print("=" * 90)


if __name__ == "__main__":
    main()
