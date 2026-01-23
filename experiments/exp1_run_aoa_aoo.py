#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py
----------------------------------------------------------------------

Exp1: AoA/AoO encoder variants, trained under ONE consistent setup,
evaluated per-BER using stratified sampling.

IMPORTANT (2026-01-19):
- DOES NOT enable curriculum training.
  (Your curriculum path currently triggers a seed kwarg mismatch in FileDiscovery.)

- Uses exp_runner.py by default (falls back to exp1_run.py)
- Forces clean/noise dirs to your NPZ dataset layout:
    clean_dir = data/datasets/lla_u32_v1
    noise_dir = data/Train_Validation

NEW (2026-01-19):
- Adds OPTIONAL round-robin training override:
    training.round_robin.enabled = True
  This is injected via the JSON config_override payload when --round_robin is set.
  (No other behavior changes.)

NEW (2026-01-21):
- Robust parsing for eval_per_ber.csv across schema versions:
    A) New evaluator (BCE + bit_acc):
       columns include: ber, mean_bce, std_bce, count_bce, mean_acc, std_acc, count_acc
    B) Legacy RMSE:
       columns include: ber, mean_rmse, std_rmse, n  (or: ber, mean, std, n)
  Script prints the correct per-BER summary table and saves a unified results CSV.

NEW (2026-01-20 DROP-IN):
- Early stopping defaults are now handled HERE (wrapper), so you don't need to pass them.
- Fixes your warnings by monitoring val_total_loss (not val_loss):
    early_stop.monitor = val_total_loss
    early_stop.patience = 30
    early_stop.min_delta = 1e-4
    early_stop.restore_best_weights = True
  These are injected via config_override and (if supported) forwarded via runner CLI flags.

Usage:
  rm -rf results/exp1 && \
  TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
  python3 experiments/exp1_run_aoa_aoo.py --repeats 1 --epochs 5000 --eval_n_per_ber 100 --round_robin

Disable early stopping:
  ... python3 experiments/exp1_run_aoa_aoo.py --no_early_stop
"""

from __future__ import annotations

import os
import re
import sys
import csv
import json
import shlex
import time
import math
import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple

try:
    import pandas as pd
except Exception:
    pd = None


# ----------------------------- paths -----------------------------

EXP_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, ".."))
CFG_DIR = os.path.join(EXP_DIR, "configs")

# Exp1 configs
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

# Force NPZ dirs (consistent with your exp_runner logs)
FORCED_CLEAN_DIR = os.path.join("data", "datasets", "lla_u32_v1")
FORCED_NOISE_DIR = os.path.join("data", "Train_Validation")


# ----------------------------- helpers -----------------------------

def _ensure_repo_root_on_path() -> None:
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def load_yaml_safe(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_cmd(cmd_list: List[str], env=None, cwd=None) -> Tuple[int, List[str]]:
    """Run subprocess, streaming output; return (rc, stdout_lines)."""
    print(f"\n[RUN] {' '.join(shlex.quote(c) for c in cmd_list)}")
    proc = subprocess.Popen(
        cmd_list,
        cwd=cwd or REPO_ROOT,
        env=env or os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    lines: List[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line.rstrip("\n"))
    finally:
        proc.wait()
    return int(proc.returncode), lines


def extract_param_count(lines: List[str]) -> Optional[str]:
    for line in reversed(lines):
        if "Total params:" in line or "total params:" in line.lower():
            m = re.search(r"(?:Total|total)\s+params?:?\s*([\d,]+)", line, re.IGNORECASE)
            if m:
                return m.group(1)
    return None


def _to_float(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.strip() == "":
            return default
        return float(x)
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


def parse_eval_per_ber_csv(csv_path: str) -> Tuple[str, List[dict]]:
    """
    Robust parser for eval_per_ber.csv.

    Returns:
      mode: "bce_acc" or "rmse"
      rows: list of dicts

    mode == "bce_acc":
      dict keys:
        ber, n_eval,
        bce_mean, bce_std,
        acc_mean, acc_std

    mode == "rmse":
      dict keys:
        ber, n_eval,
        rmse_mean, rmse_std, rmse_min, rmse_max
    """
    rows: List[dict] = []
    try:
        if pd is not None:
            df = pd.read_csv(csv_path)
            cols = set(df.columns)

            # New evaluator schema (BCE + bit_acc)
            if {"ber", "mean_bce", "mean_acc"}.issubset(cols):
                for _, r in df.iterrows():
                    ber = _to_int(r.get("ber", None))
                    n_eval = _to_int(r.get("count_bce", r.get("count_acc", 0)))
                    rows.append({
                        "ber": ber,
                        "n_eval": n_eval,
                        "bce_mean": _to_float(r.get("mean_bce", None)),
                        "bce_std": _to_float(r.get("std_bce", None)),
                        "acc_mean": _to_float(r.get("mean_acc", None)),
                        "acc_std": _to_float(r.get("std_acc", None)),
                    })
                return "bce_acc", rows

            # Explicit RMSE schema
            if {"ber", "mean_rmse"}.issubset(cols):
                for _, r in df.iterrows():
                    ber = _to_int(r.get("ber", None))
                    n_eval = _to_int(r.get("n", r.get("count", 0)))
                    rows.append({
                        "ber": ber,
                        "n_eval": n_eval,
                        "rmse_mean": _to_float(r.get("mean_rmse", None)),
                        "rmse_std": _to_float(r.get("std_rmse", None)),
                        "rmse_min": _to_float(r.get("min", None)),
                        "rmse_max": _to_float(r.get("max", None)),
                    })
                return "rmse", rows

            # Legacy generic schema (assume RMSE)
            if {"ber", "mean"}.issubset(cols):
                for _, r in df.iterrows():
                    ber = _to_int(r.get("ber", None))
                    n_eval = _to_int(r.get("n", r.get("count", 0)))
                    rows.append({
                        "ber": ber,
                        "n_eval": n_eval,
                        "rmse_mean": _to_float(r.get("mean", None)),
                        "rmse_std": _to_float(r.get("std", None)),
                        "rmse_min": _to_float(r.get("min", None)),
                        "rmse_max": _to_float(r.get("max", None)),
                    })
                return "rmse", rows

            raise KeyError(f"Unrecognized eval_per_ber.csv schema. Columns={sorted(cols)}")

        # CSV-only fallback (no pandas)
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])

            if {"ber", "mean_bce", "mean_acc"}.issubset(cols):
                for r in reader:
                    rows.append({
                        "ber": _to_int(r.get("ber", None)),
                        "n_eval": _to_int(r.get("count_bce", r.get("count_acc", 0))),
                        "bce_mean": _to_float(r.get("mean_bce", None)),
                        "bce_std": _to_float(r.get("std_bce", None)),
                        "acc_mean": _to_float(r.get("mean_acc", None)),
                        "acc_std": _to_float(r.get("std_acc", None)),
                    })
                return "bce_acc", rows

            if "mean_rmse" in cols:
                for r in reader:
                    rows.append({
                        "ber": _to_int(r.get("ber", None)),
                        "n_eval": _to_int(r.get("n", r.get("count", 0))),
                        "rmse_mean": _to_float(r.get("mean_rmse", None)),
                        "rmse_std": _to_float(r.get("std_rmse", None)),
                        "rmse_min": _to_float(r.get("min", None)),
                        "rmse_max": _to_float(r.get("max", None)),
                    })
                return "rmse", rows

            if "mean" in cols:
                for r in reader:
                    rows.append({
                        "ber": _to_int(r.get("ber", None)),
                        "n_eval": _to_int(r.get("n", r.get("count", 0))),
                        "rmse_mean": _to_float(r.get("mean", None)),
                        "rmse_std": _to_float(r.get("std", None)),
                        "rmse_min": _to_float(r.get("min", None)),
                        "rmse_max": _to_float(r.get("max", None)),
                    })
                return "rmse", rows

            raise KeyError(f"Unrecognized eval_per_ber.csv schema. Columns={sorted(cols)}")

    except Exception as e:
        print(f"[WARN] Failed to parse {csv_path}: {e}")
        return "unknown", []


def _detect_runner(args_runner: Optional[str]) -> str:
    if args_runner:
        return os.path.abspath(args_runner)
    cand1 = os.path.join(REPO_ROOT, "experiments", "exp_runner.py")
    if os.path.exists(cand1):
        return cand1
    return os.path.join(REPO_ROOT, "experiments", "exp1_run.py")


@dataclass
class RunnerInfo:
    runner_path: str
    python_exe: str
    help_text: str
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
    except Exception as e:
        help_text = f"[WARN] Could not get help for runner: {e}"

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

    return RunnerInfo(runner_path=runner_path, python_exe=python_exe, help_text=help_text, flags=uniq)


def _runner_supports(ri: RunnerInfo, flag: str) -> bool:
    return flag in set(ri.flags)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_tmp_override(payload: dict) -> str:
    tf = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(payload, tf, indent=2, sort_keys=True)
    tf.flush()
    tf.close()
    return tf.name


def _as_bool01(x: Any) -> bool:
    try:
        if isinstance(x, bool):
            return bool(x)
        if isinstance(x, (int, float)):
            return bool(int(x) != 0)
        if isinstance(x, str):
            s = x.strip().lower()
            if s in ("1", "true", "yes", "y", "on"):
                return True
            if s in ("0", "false", "no", "n", "off"):
                return False
        return bool(x)
    except Exception:
        return False


# ----------------------------- override -----------------------------

def create_no_curriculum_mixed_eval_override(
    train_bers: List[int],
    train_noise_types: List[str],
    eval_n_per_ber: int,
    *,
    enable_round_robin: bool,
    rr_batches_per_turn: int,
    rr_steps_per_epoch: Optional[int],
    rr_force_rotate_steps: Optional[int],
    max_train_windows: int,
    batch_size: int,
    # Early stopping defaults
    early_stop_enabled: bool,
    early_stop_monitor: str,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_restore_best: bool,
) -> dict:
    """
    Override that:
      - explicitly disables curriculum
      - forces correct data dirs
      - keeps eval stratified per BER
      - optionally enables training.round_robin
      - injects early stopping + checkpoint monitor config so we never depend on val_loss

    This is intentionally redundant across key paths because your repo has had multiple
    callback-schema versions over time. Unknown keys are harmless.
    """
    payload: Dict[str, Any] = {}

    # Force correct data paths for ALL configs
    payload["paths"] = {
        "clean_dir": FORCED_CLEAN_DIR,
        "noise_dir": FORCED_NOISE_DIR,
    }

    # Hard-disable curriculum
    payload["train_curriculum"] = {"enabled": False}

    # Narrative hints (harmless if unused by runner)
    payload["ber_limit"] = int(max(train_bers)) if train_bers else 40
    payload["train_bers"] = [int(x) for x in train_bers]
    payload["train_noise_types"] = [str(x) for x in train_noise_types]

    # Stratified evaluation (support both new + legacy keys)
    payload["evaluation"] = {"n_per_ber": int(eval_n_per_ber), "use_stratified": True}
    payload["eval_use_stratified"] = True

    # ------------------- early stopping + checkpoint monitor -------------------
    es_cfg = {
        "enabled": bool(early_stop_enabled),
        "monitor": str(early_stop_monitor),
        "patience": int(early_stop_patience),
        "min_delta": float(early_stop_min_delta),
        "restore_best_weights": bool(early_stop_restore_best),
        # also include common alternative key names:
        "restore_best": bool(early_stop_restore_best),
    }
    ck_cfg = {
        "enabled": True,
        "monitor": str(early_stop_monitor),
        "save_best_only": True,
    }

    # Common schema: callbacks.early_stop / callbacks.checkpoint
    payload.setdefault("callbacks", {})
    if isinstance(payload["callbacks"], dict):
        payload["callbacks"]["early_stop"] = es_cfg
        payload["callbacks"]["checkpoint"] = ck_cfg

    # Common schema: early_stop / checkpoint top-level
    payload["early_stop"] = es_cfg
    payload["checkpoint"] = ck_cfg

    # Common schema: training.early_stop.*
    payload.setdefault("training", {})
    if isinstance(payload["training"], dict):
        payload["training"]["early_stop"] = es_cfg

    # ------------------- round-robin training -------------------
    if enable_round_robin:
        # Derive steps_per_epoch if not explicitly provided
        if rr_steps_per_epoch is None:
            rr_steps_per_epoch = int(math.ceil(float(max_train_windows) / float(max(1, batch_size))))

        rr_cfg: Dict[str, Any] = {
            "enabled": True,
            "batches_per_turn": int(rr_batches_per_turn),
            "steps_per_epoch": int(rr_steps_per_epoch),
            "shuffle_within_pair": False,
            "ber_order": [int(x) for x in train_bers],
        }
        if rr_force_rotate_steps is not None:
            rr_cfg["force_rotate_steps"] = int(rr_force_rotate_steps)

        if isinstance(payload["training"], dict):
            payload["training"]["round_robin"] = rr_cfg

    return payload


# ----------------------------- main -----------------------------

def main() -> None:
    _ensure_repo_root_on_path()

    ap = argparse.ArgumentParser(description="Exp1 AoA/AoO using exp_runner (NO curriculum training).")

    ap.add_argument("--configs_dir", default=CFG_DIR, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--runner", default=None, help="Override runner path (default: experiments/exp_runner.py)")

    # Training params
    ap.add_argument("--epochs", type=int, default=30, help="Training epochs (default: 30)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    ap.add_argument("--max_train_windows", type=int, default=256, help="Max training windows (default: 256)")

    # Round-robin training
    ap.add_argument("--round_robin", action="store_true",
                    help="Enable round-robin training (trajectory streams by BER).")
    ap.add_argument("--rr_batches_per_turn", type=int, default=8,
                    help="Batches per BER before switching (default: 8)")
    ap.add_argument("--rr_steps_per_epoch", type=int, default=None,
                    help="Steps per epoch (default: derived from max_train_windows/batch_size)")
    ap.add_argument("--rr_force_rotate_steps", type=int, default=None,
                    help="Force rotate after N steps within a trajectory (default: disabled)")

    # Narrative knobs (not curriculum)
    ap.add_argument("--train_bers", type=int, nargs="*", default=[10, 20, 30, 40],
                    help="BER levels in narrative (default: 10 20 30 40)")
    ap.add_argument("--train_noise_types", type=str, nargs="*", default=["uniform", "burst", "mixed"],
                    help="Noise types in narrative (default: uniform burst mixed)")

    # Evaluation
    ap.add_argument("--eval_n_per_ber", type=int, default=100, help="Eval files per BER level (default: 100)")

    # Repeats
    ap.add_argument("--repeats", type=int, default=1, help="Number of independent runs per model (default: 1)")
    ap.add_argument("--seed", type=int, default=1337, help="Base random seed (default: 1337)")

    # AoO settings
    ap.add_argument("--ao_k", type=int, default=4, help="Superwindow count for AoO (default: 4)")
    ap.add_argument("--ao_stride", type=int, default=None,
                    help="Superwindow stride for AoO (default: receptive_field from base.yaml)")

    # Skip stages
    ap.add_argument("--skip_aoa", action="store_true", help="Skip apples-to-apples models")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip apples-to-oranges models")

    # ------------------- Early stopping defaults (NEW) -------------------
    ap.add_argument("--no_early_stop", action="store_true", help="Disable early stopping.")
    ap.add_argument("--early_stop_monitor", type=str, default="val_total_loss",
                    help="Metric to monitor for early stopping/checkpointing (default: val_total_loss)")
    ap.add_argument("--early_stop_patience", type=int, default=30,
                    help="Early stop patience (default: 30)")
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4,
                    help="Minimum improvement to count as progress (default: 1e-4)")
    ap.add_argument("--early_stop_restore_best", type=int, default=1,
                    help="Restore best weights on stop (1/0) (default: 1)")

    args = ap.parse_args()

    # Validate configs dir
    base_yaml = os.path.join(args.configs_dir, "base.yaml")
    if not os.path.exists(base_yaml):
        sys.exit(f"[ERROR] base.yaml not found in {args.configs_dir}")

    # Base config for out_root / receptive_field
    base_cfg = load_yaml_safe(base_yaml)
    out_root = (base_cfg.get("paths", {}) or {}).get("out_root", os.path.join("results", "exp1"))
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = int(args.ao_stride) if args.ao_stride is not None else int(base_rf)

    # Runner detection
    runner_path = _detect_runner(args.runner)
    python_exe = sys.executable
    ri = _get_runner_info(runner_path, python_exe)

    # Early stop derived
    early_stop_enabled = not bool(args.no_early_stop)
    early_stop_restore_best = _as_bool01(args.early_stop_restore_best)

    print(f"[INFO] Using runner: {ri.runner_path}")
    print(f"[INFO] Runner flags detected: {len(ri.flags)}")

    # Summary
    print("=" * 80)
    print("MIXED BER SETUP - EXP1 (AoA/AoO) USING EXP_RUNNER (NO CURRICULUM TRAINING)")
    print("=" * 80)
    print(f"Training BER levels (narrative): {args.train_bers}")
    print(f"Training noise types (narrative): {args.train_noise_types}")
    print(f"Training epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Max train windows: {args.max_train_windows}")
    print(f"Evaluation files per BER: {args.eval_n_per_ber}")
    print(f"Independent repeats: {args.repeats}")
    print(f"Base seed: {args.seed}")
    print(f"Output root (from base.yaml): {out_root}")
    print(f"FORCED clean_dir: {FORCED_CLEAN_DIR}")
    print(f"FORCED noise_dir: {FORCED_NOISE_DIR}")

    if early_stop_enabled:
        print(f"Early stopping: ENABLED monitor={args.early_stop_monitor} "
              f"patience={args.early_stop_patience} min_delta={args.early_stop_min_delta} "
              f"restore_best={int(early_stop_restore_best)}")
    else:
        print("Early stopping: DISABLED")

    if args.round_robin:
        print(f"Round-robin training: ENABLED (batches_per_turn={args.rr_batches_per_turn}, "
              f"steps_per_epoch={args.rr_steps_per_epoch}, force_rotate_steps={args.rr_force_rotate_steps})")
    else:
        print("Round-robin training: DISABLED")
    print("=" * 80)
    print()

    # Count models
    total_models = 0
    if not args.skip_aoa:
        total_models += len(DEFAULT_CONFIGS) * max(1, int(args.repeats))
    if not args.skip_aoo:
        total_models += len(ATTN_CONFIGS) * max(1, int(args.repeats))
    print(f"Total models to train: {total_models}")
    print("=" * 80)
    print()

    # Track results
    start_time = time.time()
    completed = 0

    # Unified results schema (works for both BCE/ACC and RMSE)
    all_results: List[dict] = []
    param_counts: Dict[str, str] = {}

    # Shared passthrough flags (only if runner supports them)
    passthrough: List[str] = []
    if _runner_supports(ri, "--epochs"):
        passthrough += ["--epochs", str(int(args.epochs))]
    if _runner_supports(ri, "--batch_size"):
        passthrough += ["--batch_size", str(int(args.batch_size))]
    if _runner_supports(ri, "--max_train_windows"):
        passthrough += ["--max_train_windows", str(int(args.max_train_windows))]
    if _runner_supports(ri, "--eval_n_per_ber"):
        passthrough += ["--eval_n_per_ber", str(int(args.eval_n_per_ber))]

    # Early stop passthrough (if runner supports); otherwise override payload still covers it.
    es_passthrough: List[str] = []
    if early_stop_enabled:
        if _runner_supports(ri, "--early_stop_monitor"):
            es_passthrough += ["--early_stop_monitor", str(args.early_stop_monitor)]
        if _runner_supports(ri, "--early_stop_patience"):
            es_passthrough += ["--early_stop_patience", str(int(args.early_stop_patience))]
        if _runner_supports(ri, "--early_stop_min_delta"):
            es_passthrough += ["--early_stop_min_delta", str(float(args.early_stop_min_delta))]
        if _runner_supports(ri, "--early_stop_restore_best"):
            es_passthrough += ["--early_stop_restore_best", str(int(1 if early_stop_restore_best else 0))]
    else:
        if _runner_supports(ri, "--no_early_stop"):
            es_passthrough += ["--no_early_stop"]

    def _print_summary_table(run_name: str, mode: str, ber_rows: List[dict]) -> None:
        print()
        print(f"[RESULTS] {run_name}")
        print("-" * 80)

        if mode == "rmse":
            print(f"{'BER':<6} {'N':<6} {'Mean RMSE':<12} {'Std RMSE':<12}")
            print("-" * 80)
            for r in sorted(ber_rows, key=lambda x: x.get("ber", 0)):
                ber = int(r.get("ber", 0))
                n = int(r.get("n_eval", 0))
                mean = float(r.get("rmse_mean", float("nan")))
                std = float(r.get("rmse_std", float("nan")))
                mean_s = f"{mean:<12.6f}" if math.isfinite(mean) else f"{'NaN':<12}"
                std_s = f"{std:<12.6f}" if math.isfinite(std) else f"{'NaN':<12}"
                print(f"{ber:<6} {n:<6} {mean_s} {std_s}")
            print()
            return

        if mode == "bce_acc":
            print(f"{'BER':<6} {'N':<6} {'Mean BCE':<12} {'Std BCE':<12} {'Mean bit_acc':<14} {'Std bit_acc':<12}")
            print("-" * 80)
            for r in sorted(ber_rows, key=lambda x: x.get("ber", 0)):
                ber = int(r.get("ber", 0))
                n = int(r.get("n_eval", 0))

                bce_m = float(r.get("bce_mean", float("nan")))
                bce_s = float(r.get("bce_std", float("nan")))
                acc_m = float(r.get("acc_mean", float("nan")))
                acc_s = float(r.get("acc_std", float("nan")))

                bce_m_s = f"{bce_m:<12.6f}" if math.isfinite(bce_m) else f"{'NaN':<12}"
                bce_s_s = f"{bce_s:<12.6f}" if math.isfinite(bce_s) else f"{'NaN':<12}"
                acc_m_s = f"{acc_m:<14.6f}" if math.isfinite(acc_m) else f"{'NaN':<14}"
                acc_s_s = f"{acc_s:<12.6f}" if math.isfinite(acc_s) else f"{'NaN':<12}"

                print(f"{ber:<6} {n:<6} {bce_m_s} {bce_s_s} {acc_m_s} {acc_s_s}")
            print()
            return

        print(f"[WARN] Unknown eval mode '{mode}'. No table printed.\n")

    def train_model(config_name: str, run_name: str, seed_val: int, extra_args: Optional[List[str]] = None) -> None:
        nonlocal completed

        config_path = os.path.join(args.configs_dir, config_name)
        if not os.path.exists(config_path):
            print(f"[ERROR] Missing config: {config_path}")
            return

        print()
        print("=" * 80)
        print(f"[{completed+1}/{total_models}] Training: {run_name}")
        print("=" * 80)
        print(f"Config: {config_name}")
        print(f"Seed: {seed_val}")
        print(f"Output: {os.path.join(out_root, run_name)}")
        print()

        override = create_no_curriculum_mixed_eval_override(
            train_bers=[int(x) for x in args.train_bers],
            train_noise_types=[str(x) for x in args.train_noise_types],
            eval_n_per_ber=int(args.eval_n_per_ber),

            enable_round_robin=bool(args.round_robin),
            rr_batches_per_turn=int(args.rr_batches_per_turn),
            rr_steps_per_epoch=(int(args.rr_steps_per_epoch) if args.rr_steps_per_epoch is not None else None),
            rr_force_rotate_steps=(int(args.rr_force_rotate_steps) if args.rr_force_rotate_steps is not None else None),
            max_train_windows=int(args.max_train_windows),
            batch_size=int(args.batch_size),

            early_stop_enabled=bool(early_stop_enabled),
            early_stop_monitor=str(args.early_stop_monitor),
            early_stop_patience=int(args.early_stop_patience),
            early_stop_min_delta=float(args.early_stop_min_delta),
            early_stop_restore_best=bool(early_stop_restore_best),
        )
        override["seed"] = int(seed_val)

        override_path = _write_tmp_override(override)

        try:
            cmd = [
                python_exe, ri.runner_path,
                "--config", config_path,
                "--config_override", override_path,
                "--run_name", run_name,
            ]

            if _runner_supports(ri, "--seed"):
                cmd += ["--seed", str(int(seed_val))]

            cmd += passthrough
            cmd += es_passthrough

            if extra_args:
                cmd += extra_args

            rc, lines = run_cmd(cmd)

            if rc != 0:
                print(f"[ERROR] Training failed for {run_name}")
                return

            # Parameter count (if printed)
            pc = extract_param_count(lines)
            if pc:
                param_counts[run_name] = pc
                print(f"\n[INFO] Model '{run_name}' has {pc} parameters")

            # Parse eval results
            model_dir = os.path.join(out_root, run_name)
            eval_per_ber = os.path.join(model_dir, "eval_per_ber.csv")
            if not os.path.exists(eval_per_ber):
                print(f"[WARN] eval_per_ber.csv not found at {eval_per_ber}")
                completed += 1
                return

            mode, ber_rows = parse_eval_per_ber_csv(eval_per_ber)
            if mode == "unknown" or not ber_rows:
                print(f"[WARN] No parsed BER rows for {run_name}")
                completed += 1
                return

            is_aoo = bool(extra_args and ("--ao_k" in extra_args))

            # Save unified per-BER rows into all_results
            for r in ber_rows:
                ber = int(r.get("ber", 0))
                n_eval = int(r.get("n_eval", 0))

                out_row = {
                    "variant": run_name,
                    "config": config_name,
                    "seed": int(seed_val),
                    "ber": ber,
                    "n_eval": n_eval,
                    "eval_mode": mode,
                    "is_aoo": bool(is_aoo),

                    # BCE/ACC (new evaluator) - NaN if not present
                    "bce_mean": float("nan"),
                    "bce_std": float("nan"),
                    "acc_mean": float("nan"),
                    "acc_std": float("nan"),

                    # RMSE (legacy) - NaN if not present
                    "rmse_mean": float("nan"),
                    "rmse_std": float("nan"),
                    "rmse_min": float("nan"),
                    "rmse_max": float("nan"),
                }

                if mode == "bce_acc":
                    out_row["bce_mean"] = float(r.get("bce_mean", float("nan")))
                    out_row["bce_std"] = float(r.get("bce_std", float("nan")))
                    out_row["acc_mean"] = float(r.get("acc_mean", float("nan")))
                    out_row["acc_std"] = float(r.get("acc_std", float("nan")))
                elif mode == "rmse":
                    out_row["rmse_mean"] = float(r.get("rmse_mean", float("nan")))
                    out_row["rmse_std"] = float(r.get("rmse_std", float("nan")))
                    out_row["rmse_min"] = float(r.get("rmse_min", float("nan")))
                    out_row["rmse_max"] = float(r.get("rmse_max", float("nan")))

                all_results.append(out_row)

            # Print per-run summary table
            _print_summary_table(run_name, mode, ber_rows)

            completed += 1

            elapsed = time.time() - start_time
            avg_time = elapsed / max(1, completed)
            remaining = total_models - completed
            eta = remaining * avg_time
            print(f"[PROGRESS] Completed {completed}/{total_models} models")
            print(f"[PROGRESS] Elapsed: {elapsed/60:.1f} min, ETA: {eta/60:.1f} min")

        finally:
            try:
                os.unlink(override_path)
            except Exception:
                pass

    # ----------------------------- stage 1: AoA -----------------------------
    if not args.skip_aoa:
        print()
        print("=" * 80)
        print("STAGE 1: APPLES-TO-APPLES (AoA)")
        print("=" * 80)
        print()

        for config_name in DEFAULT_CONFIGS:
            base_name = config_name.replace("exp1_", "").replace(".yaml", "")
            for rep in range(max(1, int(args.repeats))):
                seed_val = int(args.seed) + rep
                run_name = base_name if args.repeats == 1 else f"{base_name}_rep{rep}"
                train_model(config_name, run_name, seed_val)

    # ----------------------------- stage 2: AoO -----------------------------
    if not args.skip_aoo:
        print()
        print("=" * 80)
        print("STAGE 2: APPLES-TO-ORANGES (AoO)")
        print("=" * 80)
        print()

        for config_name in ATTN_CONFIGS:
            base_name = config_name.replace("exp1_", "").replace(".yaml", "")
            for rep in range(max(1, int(args.repeats))):
                seed_val = int(args.seed) + rep
                run_name = f"{base_name}_aoo" if args.repeats == 1 else f"{base_name}_aoo_rep{rep}"

                extra_args: List[str] = []
                if _runner_supports(ri, "--ao_k"):
                    extra_args += ["--ao_k", str(int(args.ao_k))]
                if _runner_supports(ri, "--ao_stride"):
                    extra_args += ["--ao_stride", str(int(ao_stride))]

                train_model(config_name, run_name, seed_val, extra_args=extra_args)

    # ----------------------------- save summary -----------------------------
    total_time = time.time() - start_time
    print()
    print("=" * 80)
    print("ALL TRAINING COMPLETE!")
    print("=" * 80)
    print(f"Completed: {completed}/{total_models} models")
    if completed > 0:
        print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
        print(f"Average per model: {total_time/completed/60:.1f} minutes")
    print()

    # Save results CSV
    if all_results:
        ts = _now_tag()
        results_csv = os.path.join(out_root, f"exp1_aoa_aoo_results_{ts}.csv")
        fieldnames = [
            "variant", "config", "seed", "ber", "n_eval", "eval_mode", "is_aoo",
            "bce_mean", "bce_std", "acc_mean", "acc_std",
            "rmse_mean", "rmse_std", "rmse_min", "rmse_max",
        ]
        os.makedirs(out_root, exist_ok=True)
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in sorted(all_results, key=lambda x: (x["variant"], x["ber"])):
                w.writerow(r)
        print(f"[SAVED] {results_csv}")

    # Parameter counts
    if param_counts:
        print("=" * 80)
        print("MODEL PARAMETER COUNTS")
        print("=" * 80)
        for k, v in sorted(param_counts.items()):
            print(f"{k:<30} {v:>15} parameters")
        print()

    print("[OK] Exp1 AoA/AoO complete.")


if __name__ == "__main__":
    main()
