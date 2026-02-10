#!/usr/bin/env python3
"""
experiments/exp1_run_gnn_depth.py
----------------------------------------------------------------------
Depth ablation for your two current best encoders:

  A) SEF GNN (edge-weighted): gnn_sef_sef_vector_weighted
  B) Temporal32 GNN (chain_dilated + attn readout): gnn_temporal32_chain_dilated_attn

Ablation axis:
  - message passing / GNN layer depth: [2, 4, 6]

FORCED (matches your two reference wrappers):
  1) ALWAYS uses STANDARD TRAINER (RR+HM disabled)
  2) ALWAYS forces RMSE reconstruction loss + RMSE evaluation
  3) ALWAYS uses center-only target semantics
  4) Auto-generate "example bit plots" per run (PNG) and print their paths
     - Searches <out_dir> for likely eval bit artifacts (*.npz)
     - Plots any arrays with shape (T,32) or (N,T,32)
     - Saves into: <out_dir>/tmp_bit_plots/
     - Enabled by default; disable with --no_bit_plots

IMPORTANT NOTE ABOUT DEPTH KEYS
------------------------------
- SEF configs typically use: encoder.gnn_num_layers
- Temporal32 encoder (temporal_gnn_bit32) reads: encoder.temporal_graph.num_layers
  (see models/encoder_factory.py -> _build_temporal_gnn_sequence_encoder()).

This wrapper sets:
  - encoder.temporal_graph.num_layers = depth   (PRIMARY for temporal)
  plus generic fallbacks:
  - encoder.gnn_num_layers = depth
  - encoder.num_layers     = depth
  - encoder.depth          = depth
  - encoder.message_passing_steps = depth
  - encoder.mp_steps       = depth

Also, for temporal runs we explicitly set:
  - encoder.type = "temporal_gnn_bit32"
so encoder_factory resolves correctly even if the base YAML is missing encoder.type.

Usage example:
  python3 experiments/exp1_run_gnn_depth.py \
    --out_root results/exp1_gnn_depth_full \
    --noise_dir data/Train_Validation \
    --clean_dir data/Clean \
    --epochs 5000 --batch_size 32 --max_train_windows 5000 \
    --eval_n_per_ber 20 --repeats 5 --gpus 0 \
    --early_stop --early_patience 10 --early_min_delta 0.0 --early_restore_best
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
    raise RuntimeError("numpy is required for exp1_run_gnn_depth.py") from e

try:
    import pandas as pd
except Exception:
    pd = None

# Matplotlib (headless)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    raise RuntimeError("matplotlib is required for example bit plots") from e

# Reuse stable YAML helpers from exp1_run.py
from experiments.exp1_run import ensure_dirs  # type: ignore

CFG_DIR_DEFAULT = os.path.join(EXP_DIR, "configs")

# Base configs (override via CLI if you want)
DEFAULT_SEF_CONFIG = "exp1_gnn_sef_base.yaml"
DEFAULT_SEF_ATTN_CONFIG = "exp1_gnn_sef_base_attn.yaml"              # optional
DEFAULT_TEMPORAL_CONFIG = "exp1_gnn_temporal32_base.yaml"
DEFAULT_TEMPORAL_ATTN_CONFIG = "exp1_gnn_temporal32_base_attn.yaml"  # optional

# Current dataset layout
FORCED_CLEAN_DIR_REL = os.path.join("data", "Clean")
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


def _force_standard_trainer(ov: Dict[str, Any]) -> None:
    """
    ALWAYS standard trainer, NO RR, NO HM (all known mirrors).
    """
    ov.setdefault("training", {})

    # Trainer selection
    ov["training"]["trainer"] = "standard"
    ov["training"]["trainer_type"] = "standard"
    ov["training"]["train_loop"] = "standard"
    ov["training"]["mode"] = "standard"

    # Disable RR (all known mirrors)
    ov["training"]["round_robin"] = {"enabled": False}
    ov["training"].pop("round_robin_enabled", None)
    ov.pop("round_robin", None)
    ov.pop("train_curriculum", None)
    ov.pop("curriculum", None)

    # Disable HM (known mirrors)
    ov.pop("hard_mining", None)
    ov["training"]["hard_mining"] = False
    ov["training"]["hard_mining_enabled"] = False
    ov["training"]["use_hard_mining"] = False
    ov["training"]["hm_enabled"] = False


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


# ----------------------------------------------------------------------
# Bit plot helpers
# ----------------------------------------------------------------------
def _as_Tx32(arr: np.ndarray) -> Optional[np.ndarray]:
    """
    Accepts:
      (T,32) -> (T,32)
      (N,T,32) -> first sample => (T,32)
    """
    if not isinstance(arr, np.ndarray):
        return None
    if arr.ndim == 2 and arr.shape[1] == 32:
        return arr
    if arr.ndim == 3 and arr.shape[-1] == 32:
        return arr[0]
    return None


def _save_bitview_png(*, tx32: np.ndarray, out_png: str, title: str) -> None:
    """
    Bit-view:
      x-axis: time (T)
      y-axis: bits (31 at top -> 0 at bottom)
    """
    ensure_dirs(os.path.dirname(out_png))

    img = tx32.T  # (32,T)
    img = img[::-1, :]  # bit 31 at top

    plt.figure(figsize=(12, 4))
    plt.imshow(img, aspect="auto", interpolation="nearest")
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("bit (31→0)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def _pick_npz_candidates(out_dir: str) -> List[str]:
    names = []
    try:
        for fn in os.listdir(out_dir):
            if fn.endswith(".npz"):
                names.append(fn)
    except Exception:
        return []

    def _rank(fn: str) -> int:
        f = fn.lower()
        if "eval_bits" in f:
            return 0
        if "eval" in f and "bit" in f:
            return 1
        if "bits" in f:
            return 2
        return 9

    names = sorted(names, key=_rank)
    return [os.path.join(out_dir, n) for n in names]


def _make_example_bit_plots(out_dir: str, *, max_npz: int = 2, max_arrays: int = 6) -> List[str]:
    created: List[str] = []
    cand = _pick_npz_candidates(out_dir)
    if not cand:
        return created

    plot_dir = os.path.join(out_dir, "tmp_bit_plots")
    ensure_dirs(plot_dir)

    used_npz = 0
    used_arrays = 0

    for npz_path in cand:
        if used_npz >= int(max_npz) or used_arrays >= int(max_arrays):
            break
        try:
            data = np.load(npz_path, allow_pickle=False)
        except Exception:
            continue

        keys = list(data.keys())
        if not keys:
            continue

        def _k_rank(k: str) -> int:
            kk = k.lower()
            if "noisy" in kk:
                return 0
            if "clean" in kk or "target" in kk:
                return 1
            if "pred" in kk:
                return 2
            if "prob" in kk or "p_" in kk:
                return 3
            return 9

        keys = sorted(keys, key=_k_rank)

        any_plotted = False
        for k in keys:
            if used_arrays >= int(max_arrays):
                break
            try:
                arr = data[k]
            except Exception:
                continue
            if not isinstance(arr, np.ndarray):
                continue
            tx32 = _as_Tx32(arr)
            if tx32 is None:
                continue

            base = os.path.basename(npz_path).replace(".npz", "")
            safe_k = "".join([c if (c.isalnum() or c in ("_", "-")) else "_" for c in str(k)])[:60]
            out_png = os.path.join(plot_dir, f"{base}__{safe_k}.png")

            title = f"{os.path.basename(npz_path)} :: {k}  (T={tx32.shape[0]})"
            try:
                _save_bitview_png(tx32=tx32, out_png=out_png, title=title)
                created.append(out_png)
                used_arrays += 1
                any_plotted = True
            except Exception:
                continue

        if any_plotted:
            used_npz += 1

    return created


# ----------------------------------------------------------------------
# Override builders
# ----------------------------------------------------------------------
def _common_forced_override(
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
    early_stop_enabled: bool,
    early_monitor: str,
    early_mode: str,
    early_patience: int,
    early_min_delta: float,
    early_restore_best: bool,
    early_start_epoch: int,
) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)

    # FORCE RMSE everywhere
    ov["loss"] = {
        "recon_type": "rmse",
        "loss_type": "rmse",
        "name": "rmse",
        "metric": "rmse",
        "objective": "rmse",
    }
    ov["recon_type"] = "rmse"
    ov["loss_type"] = "rmse"

    # Paths (force absolute)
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

    # Disable LR plateau (consistent with your wrappers)
    ov["lr_plateau"] = {"enabled": False}

    # Training controls
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "train_bers": [int(b) for b in bers],
        "balance_ber": True,
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)

    ov["training"] = tr
    ov["epochs"] = int(epochs)
    ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)

    # Evaluation forced flags
    _apply_rmse_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # Center-only
    _apply_center_only_task_semantics(ov)

    # Early stopping
    if not bool(early_stop_enabled):
        ov["early_stop"] = {"enabled": False}
    else:
        monitor = str(early_monitor).strip()
        if monitor == "val_loss":
            monitor = "val_reconstruction_loss"
        ov["early_stop"] = {
            "enabled": True,
            "monitor": monitor,
            "mode": str(early_mode),
            "patience": int(early_patience),
            "min_delta": float(early_min_delta),
            "restore_best_weights": bool(early_restore_best),
            "start_epoch": int(early_start_epoch),
        }

    # Force standard trainer
    _force_standard_trainer(ov)

    return ov


def _apply_depth_keys(ov: Dict[str, Any], depth: int) -> None:
    """
    Set a handful of common depth keys so different encoder implementations
    can pick up the intended depth without you having to remember the exact one.

    IMPORTANT:
    - temporal_gnn_bit32 reads encoder.temporal_graph.num_layers
    """
    ov.setdefault("encoder", {})
    if not isinstance(ov["encoder"], dict):
        ov["encoder"] = {}

    e = ov["encoder"]
    e["gnn_num_layers"] = int(depth)           # SEF-style key
    e["num_layers"] = int(depth)               # generic
    e["depth"] = int(depth)                    # generic
    e["message_passing_steps"] = int(depth)    # generic / common naming
    e["mp_steps"] = int(depth)                 # generic / common naming

    # PRIMARY for temporal encoder:
    e.setdefault("temporal_graph", {})
    if isinstance(e.get("temporal_graph", None), dict):
        e["temporal_graph"]["num_layers"] = int(depth)


def _apply_sef_vector_weighted_settings(ov: Dict[str, Any], *, use_attn_readout: bool) -> None:
    """
    Configure encoder to match your best SEF variant:
      - edge_weighting.mode = vector_sigmoid
      - optionally readout=attn
    """
    ov.setdefault("gnn_wording", {})
    if isinstance(ov["gnn_wording"], dict):
        ov["gnn_wording"]["mode"] = "sign_exp_frac_padded"
        ov["gnn_wording"]["bit_order"] = "msb_first"

    ov.setdefault("encoder", {})
    if isinstance(ov["encoder"], dict):
        ov["encoder"].setdefault("edge_weighting", {})
        if isinstance(ov["encoder"]["edge_weighting"], dict):
            ov["encoder"]["edge_weighting"]["mode"] = "vector_sigmoid"
            ov["encoder"]["edge_weighting"]["hidden"] = 64
            ov["encoder"]["edge_weighting"]["dropout"] = 0.0

        if bool(use_attn_readout):
            ov["encoder"]["readout"] = "attn"
            ov["encoder"].setdefault("readout_attn", {})
            if isinstance(ov["encoder"]["readout_attn"], dict):
                ov["encoder"]["readout_attn"].setdefault("attn_dim", 64)
                ov["encoder"]["readout_attn"].setdefault("dropout", 0.0)
        else:
            ov["encoder"].setdefault("readout", "mean")


def _apply_temporal_chain_dilated_attn_settings(
    ov: Dict[str, Any],
    *,
    dilations: List[int],
    window_radius: int,
    rel_time_enabled: bool,
) -> None:
    """
    Configure encoder to match your best Temporal32 variant:
      - encoder.type = temporal_gnn_bit32   (critical: prevents fallback)
      - topology = chain_dilated
      - dilations = given
      - readout = attn
      - edge_weighting.mode = vector_sigmoid
      - rel-time encoding on/off
    """
    ov.setdefault("gnn_wording", {})
    if isinstance(ov["gnn_wording"], dict):
        ov["gnn_wording"]["mode"] = "sign_exp_frac_padded"
        ov["gnn_wording"]["bit_order"] = "msb_first"

    ov.setdefault("encoder", {})
    if isinstance(ov["encoder"], dict):
        # CRITICAL: make temporal encoder selection explicit
        ov["encoder"]["type"] = "temporal_gnn_bit32"

        # Temporal graph knobs
        ov["encoder"].setdefault("temporal_graph", {})
        tg = ov["encoder"]["temporal_graph"]
        if isinstance(tg, dict):
            tg["enabled"] = True
            tg["topology"] = "chain_dilated"
            tg["dilations"] = [int(x) for x in dilations]
            tg["window_radius"] = int(window_radius)
            tg["window_to_center"] = False

            tg.setdefault("rel_time_encoding", {})
            if isinstance(tg["rel_time_encoding"], dict):
                tg["rel_time_encoding"]["enabled"] = bool(rel_time_enabled)
                tg["rel_time_encoding"]["mode"] = "rel_dt"
                tg["rel_time_encoding"].setdefault("dim", 16)
                tg["rel_time_encoding"].setdefault("dropout", 0.0)

        # Edge weighting (vector)
        ov["encoder"].setdefault("edge_weighting", {})
        if isinstance(ov["encoder"]["edge_weighting"], dict):
            ov["encoder"]["edge_weighting"]["mode"] = "vector_sigmoid"
            ov["encoder"]["edge_weighting"]["hidden"] = 64
            ov["encoder"]["edge_weighting"]["dropout"] = 0.0

        # Attn readout
        ov["encoder"]["readout"] = "attn"
        ov["encoder"].setdefault("readout_attn", {})
        if isinstance(ov["encoder"]["readout_attn"], dict):
            ov["encoder"]["readout_attn"].setdefault("attn_dim", 64)
            ov["encoder"]["readout_attn"].setdefault("dropout", 0.0)


# ----------------------------------------------------------------------
# Runner / scheduler
# ----------------------------------------------------------------------
@dataclass
class Variant:
    tag: str
    group: str          # "sef" or "temporal"
    depth: int
    config_name: str


@dataclass
class Job:
    run_name: str
    config_name: str
    config_path: str
    out_dir: str
    override_path: str
    seed: int
    variant_tag: str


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
        "--batch_size",
        str(int(batch_size)),
    ]

    if max_train_windows is not None:
        cmd += ["--max_train_windows", str(int(max_train_windows))]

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
    ap = argparse.ArgumentParser(
        description="Depth ablation for best encoders (FORCED: standard trainer + RMSE + bit plots)."
    )

    ap.add_argument("--configs_dir", default=CFG_DIR_DEFAULT, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--runner", default=os.path.join("experiments", "exp_runner.py"), help="Path to exp_runner.py")

    ap.add_argument("--out_root", default=os.path.join("results", "exp1_depth_ablation_best"), help="Output root for runs")
    ap.add_argument("--run_prefix", default="", help="Optional prefix for run_name folders")

    # Base config names
    ap.add_argument("--sef_config", default=DEFAULT_SEF_CONFIG, help="Base SEF config YAML filename")
    ap.add_argument("--sef_attn_config", default=DEFAULT_SEF_ATTN_CONFIG, help="Optional SEF attn base config YAML filename")
    ap.add_argument("--temporal_config", default=DEFAULT_TEMPORAL_CONFIG, help="Base temporal config YAML filename")
    ap.add_argument("--temporal_attn_config", default=DEFAULT_TEMPORAL_ATTN_CONFIG, help="Optional temporal attn base config YAML filename")
    ap.add_argument("--no_attn_configs", action="store_true", help="Do not include *_attn configs even if present.")

    # Depth sweep
    ap.add_argument("--depths", type=str, default="2,4,6", help="Comma-separated depths to test (default: 2,4,6)")

    # Data dirs
    ap.add_argument("--noise_dir", default=None, help="Noise dir (e.g., data/Train_Validation)")
    ap.add_argument("--clean_dir", default=None, help="Clean dir root (e.g., data/Clean)")

    # Training params
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_train_windows", type=int, default=256)

    # Eval
    ap.add_argument("--eval_n_per_ber", type=int, default=100)
    ap.add_argument("--train_bers", type=str, default="10,20,30,40")

    # Repeats / seed base
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed_base", type=int, default=1337)

    # Early stopping (default OFF)
    ap.add_argument("--early_stop", action="store_true", help="Enable early stopping (default: OFF).")
    ap.add_argument("--early_monitor", type=str, default="val_reconstruction_loss", help="EarlyStopping monitor.")
    ap.add_argument("--early_mode", type=str, default="min", choices=["min", "max", "auto"])
    ap.add_argument("--early_patience", type=int, default=20)
    ap.add_argument("--early_min_delta", type=float, default=1e-4)

    rb = ap.add_mutually_exclusive_group()
    rb.add_argument("--early_restore_best", action="store_true", help="Restore best weights (default when ES on).")
    rb.add_argument("--no_early_restore_best", action="store_true", help="Do not restore best weights.")
    ap.add_argument("--early_start_epoch", type=int, default=0)

    # ------------------------------------------------------------------
    # Legacy aliases (backward-compat with other wrappers)
    # ------------------------------------------------------------------
    ap.add_argument("--early_stop_monitor", type=str, default=None, help="(legacy) alias for --early_monitor")
    ap.add_argument("--early_stop_patience", type=int, default=None, help="(legacy) alias for --early_patience")
    ap.add_argument("--early_stop_min_delta", type=float, default=None, help="(legacy) alias for --early_min_delta")
    ap.add_argument("--early_stop_restore_best", action="store_true", help="(legacy) alias for --early_restore_best")
    ap.add_argument("--no_early_stop_restore_best", action="store_true", help="(legacy) alias for --no_early_restore_best")

    # Temporal knobs
    ap.add_argument("--dilations", type=str, default="1,2,4,8", help="Dilations for chain_dilated in temporal variant.")
    ap.add_argument("--window_radius", type=int, default=128, help="Window radius (kept for completeness).")
    ap.add_argument("--no_rel_time", action="store_true", help="Disable relative-time encoding (default: ON).")

    # SEF readout selection
    ap.add_argument("--sef_use_attn_readout", action="store_true", help="Force encoder.readout='attn' for SEF runs.")

    # Bit plots - ON by default
    ap.add_argument("--no_bit_plots", action="store_true", help="Disable example bit plot generation.")
    ap.add_argument("--bit_plots_max_npz", type=int, default=2, help="Max NPZ files to scan per run.")
    ap.add_argument("--bit_plots_max_arrays", type=int, default=6, help="Max arrays to plot per run.")

    # Multi-GPU scheduling
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="TTY dashboard refresh seconds.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job.")
    ap.add_argument("--dry_run", action="store_true", help="Write overrides + print plan, but do not execute.")
    ap.add_argument("--clean_results", action="store_true", help="rm -rf <out_root>/<run_name> before running jobs.")

    args = ap.parse_args()

    # ------------------------------------------------------------------
    # Apply legacy alias mapping
    # - If any legacy early-stop args are provided, auto-enable early_stop.
    # ------------------------------------------------------------------
    legacy_used = False
    if args.early_stop_monitor is not None:
        args.early_monitor = args.early_stop_monitor
        legacy_used = True
    if args.early_stop_patience is not None:
        args.early_patience = int(args.early_stop_patience)
        legacy_used = True
    if args.early_stop_min_delta is not None:
        args.early_min_delta = float(args.early_stop_min_delta)
        legacy_used = True
    if bool(args.early_stop_restore_best):
        # Respect mutual-exclusion intent: force restore_best True.
        args.early_restore_best = True
        args.no_early_restore_best = False
        legacy_used = True
    if bool(args.no_early_stop_restore_best):
        args.no_early_restore_best = True
        args.early_restore_best = False
        legacy_used = True
    if legacy_used and (not bool(args.early_stop)):
        args.early_stop = True

    configs_dir = os.path.abspath(args.configs_dir)
    runner_py = os.path.abspath(os.path.join(REPO_ROOT, args.runner) if not os.path.isabs(args.runner) else args.runner)
    out_root_abs = os.path.abspath(args.out_root)

    if not os.path.isdir(configs_dir):
        raise FileNotFoundError(f"--configs_dir not found: {configs_dir}")
    if not os.path.isfile(runner_py):
        raise FileNotFoundError(f"--runner not found: {runner_py}")

    ensure_dirs(out_root_abs)

    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    # Depths
    depths: List[int] = []
    for p in str(args.depths).split(","):
        p = p.strip()
        if not p:
            continue
        try:
            depths.append(int(p))
        except Exception:
            pass
    if not depths:
        depths = [2, 4, 6]
    depths = [int(d) for d in depths]

    # Temporal dilations
    dils: List[int] = []
    for p in str(args.dilations).split(","):
        p = p.strip()
        if not p:
            continue
        try:
            dils.append(int(p))
        except Exception:
            pass
    if not dils:
        dils = [1, 2, 4, 8]

    # Data dirs: prefer CLI; else forced fallback
    fallback_clean, fallback_noise = _forced_dirs_abs_or_fallback()
    noise_dir_abs = os.path.abspath(args.noise_dir) if args.noise_dir else os.path.abspath(fallback_noise)
    clean_dir_abs = os.path.abspath(args.clean_dir) if args.clean_dir else os.path.abspath(fallback_clean)

    # Early stopping effective params
    early_stop_enabled = bool(args.early_stop)
    early_restore_best = True
    if early_stop_enabled:
        early_restore_best = False if bool(args.no_early_restore_best) else True
        if bool(getattr(args, "early_restore_best", False)):
            early_restore_best = True

    # Resolve config paths
    def _cfg_path(name: str) -> str:
        return os.path.join(configs_dir, name)

    sef_base = _cfg_path(str(args.sef_config))
    temporal_base = _cfg_path(str(args.temporal_config))
    if not os.path.isfile(sef_base):
        raise FileNotFoundError(f"Missing SEF config: {sef_base}")
    if not os.path.isfile(temporal_base):
        raise FileNotFoundError(f"Missing temporal config: {temporal_base}")

    sef_cfgs: List[Tuple[str, str]] = [(str(args.sef_config), sef_base)]
    temporal_cfgs: List[Tuple[str, str]] = [(str(args.temporal_config), temporal_base)]

    if not bool(args.no_attn_configs):
        sef_attn = _cfg_path(str(args.sef_attn_config))
        if os.path.isfile(sef_attn):
            sef_cfgs.append((str(args.sef_attn_config), sef_attn))
        temporal_attn = _cfg_path(str(args.temporal_attn_config))
        if os.path.isfile(temporal_attn):
            temporal_cfgs.append((str(args.temporal_attn_config), temporal_attn))

    bit_plots_enabled = not bool(args.no_bit_plots)

    # ------------------------------------------------------------------
    # Plan jobs: SEF + Temporal, for each depth, for repeats
    # ------------------------------------------------------------------
    jobs: List[Job] = []

    def _plan_group(group: str, cfgs: List[Tuple[str, str]]) -> None:
        nonlocal jobs
        for cfg_name, cfg_path in cfgs:
            cfg_tag = cfg_name.replace(".yaml", "")
            for depth in depths:
                for rep in range(max(1, int(args.repeats))):
                    seed = int(args.seed_base) + int(rep)

                    # run_name
                    vtag = f"{group}_depth{depth}"
                    run_name = f"{cfg_tag}__{vtag}_rep{rep}" if int(args.repeats) > 1 else f"{cfg_tag}__{vtag}"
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

                    # base forced override
                    ov = _common_forced_override(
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
                        early_stop_enabled=bool(early_stop_enabled),
                        early_monitor=str(args.early_monitor),
                        early_mode=str(args.early_mode),
                        early_patience=int(args.early_patience),
                        early_min_delta=float(args.early_min_delta),
                        early_restore_best=bool(early_restore_best),
                        early_start_epoch=int(args.early_start_epoch),
                    )

                    # depth keys (includes temporal_graph.num_layers)
                    _apply_depth_keys(ov, depth=int(depth))

                    # group-specific best-variant knobs
                    if group == "sef_vector_weighted":
                        _apply_sef_vector_weighted_settings(ov, use_attn_readout=bool(args.sef_use_attn_readout))
                    elif group == "temporal_chain_dilated_attn":
                        _apply_temporal_chain_dilated_attn_settings(
                            ov,
                            dilations=dils,
                            window_radius=int(args.window_radius),
                            rel_time_enabled=(not bool(args.no_rel_time)),
                        )
                    else:
                        raise RuntimeError(f"Unknown group: {group}")

                    override_path = os.path.join(out_dir, "config_override.json")
                    with open(override_path, "w", encoding="utf-8") as f:
                        json.dump(ov, f, indent=2, sort_keys=True)

                    jobs.append(
                        Job(
                            run_name=run_name,
                            config_name=cfg_name,
                            config_path=cfg_path,
                            out_dir=out_dir,
                            override_path=override_path,
                            seed=seed,
                            variant_tag=vtag,
                        )
                    )

    _plan_group("sef_vector_weighted", sef_cfgs)
    _plan_group("temporal_chain_dilated_attn", temporal_cfgs)

    total_jobs = len(jobs)
    if total_jobs == 0:
        print("[INFO] No jobs to run. Exiting.")
        return

    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip() != ""]
    if not gpu_ids:
        gpu_ids = ["0"]

    # ------------------------------------------------------------------
    # Print plan summary
    # ------------------------------------------------------------------
    print("=" * 100)
    print("DEPTH ABLATION (BEST ENCODERS) (FORCED: STANDARD trainer + RMSE + center-only)")
    print("=" * 100)
    print(f"Runner: {runner_py}")
    print(f"out_root: {out_root_abs}")
    print(f"FORCED noise_dir: {noise_dir_abs}")
    print(f"FORCED clean_dir: {clean_dir_abs}")
    print()
    print(f"Depths: {depths}")
    print(f"Repeats: {int(args.repeats)} | Base seed: {int(args.seed_base)}")
    print(f"Epoch cap: {int(args.epochs)} | Batch: {int(args.batch_size)} | Max windows: {int(args.max_train_windows)}")
    print(f"Eval n/BER: {int(args.eval_n_per_ber)} | train_bers={bers}")
    print()
    print("Groups:")
    print("  - SEF best variant          : edge_weighting.mode=vector_sigmoid" + (" + readout=attn" if args.sef_use_attn_readout else ""))
    print(f"  - Temporal best variant     : encoder.type=temporal_gnn_bit32 topology=chain_dilated dilations={dils} readout=attn rel_time={'ON' if not args.no_rel_time else 'OFF'}")
    print()
    print("TRAINER: standard (forced; RR+HM disabled)")
    print("LOSS: rmse (forced)")
    print(f"Example bit plots: {'ON' if bit_plots_enabled else 'OFF'}")
    if bit_plots_enabled:
        print(f"  bit_plots_max_npz={int(args.bit_plots_max_npz)} bit_plots_max_arrays={int(args.bit_plots_max_arrays)}")
    if early_stop_enabled:
        print("Early stopping: ON")
        print(
            f"  monitor={args.early_monitor} mode={args.early_mode} "
            f"patience={int(args.early_patience)} min_delta={float(args.early_min_delta)} "
            f"restore_best={int(bool(early_restore_best))} start_epoch={int(args.early_start_epoch)}"
        )
    else:
        print("Early stopping: OFF")
    print()
    print(f"GPUs: {gpu_ids} (parallel slots={len(gpu_ids)})")
    print(f"Total runs planned: {total_jobs}")
    print("=" * 100)
    print()

    if bool(args.dry_run):
        print("[DRY RUN] Overrides written. Jobs planned:")
        for j in jobs[:200]:
            print(f"  - {j.run_name:>60}  cfg={j.config_name:<32} variant={j.variant_tag:<28} seed={j.seed:<6}")
        if len(jobs) > 200:
            print(f"  ... ({len(jobs) - 200} more)")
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
        print("=" * 100)
        print("DEPTH ABLATION DASHBOARD")
        print("=" * 100)
        print(f"[TIME] elapsed_min={elapsed/60.0:.1f}   completed={completed}/{total_jobs}   pending={len(pending)}")
        print("-" * 100)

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

        print("-" * 100)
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
            print("-" * 100)
        sys.stdout.flush()

    def _finalize_job(a: ActiveJob) -> None:
        nonlocal completed

        job = a.job
        rc = int(a.proc.returncode) if a.proc.returncode is not None else -999
        elapsed_s = time.time() - a.start_ts

        eval_per_ber = os.path.join(job.out_dir, "eval_per_ber.csv")
        ber_rows, overall_rmse = _parse_eval_per_ber_rmse(eval_per_ber)

        active_recon = _read_effective_config_field(job.out_dir, ["loss", "recon_type"])
        active_eval_mode = _read_effective_config_field(job.out_dir, ["evaluation", "eval_mode"])
        active_trainer = _read_effective_config_field(job.out_dir, ["training", "trainer"])
        active_rr = _read_effective_config_field(job.out_dir, ["training", "round_robin", "enabled"])
        active_hm = _read_effective_config_field(job.out_dir, ["training", "hard_mining"])

        # Depth verification (best-effort)
        active_depth_a = _read_effective_config_field(job.out_dir, ["encoder", "gnn_num_layers"])
        active_depth_b = _read_effective_config_field(job.out_dir, ["encoder", "num_layers"])
        active_depth_c = _read_effective_config_field(job.out_dir, ["encoder", "depth"])
        active_mp_steps = _read_effective_config_field(job.out_dir, ["encoder", "message_passing_steps"])
        active_mp_steps2 = _read_effective_config_field(job.out_dir, ["encoder", "mp_steps"])
        active_temporal_layers = _read_effective_config_field(job.out_dir, ["encoder", "temporal_graph", "num_layers"])

        # Example bit plots
        bit_pngs: List[str] = []
        if bit_plots_enabled and rc == 0:
            try:
                bit_pngs = _make_example_bit_plots(
                    job.out_dir,
                    max_npz=int(args.bit_plots_max_npz),
                    max_arrays=int(args.bit_plots_max_arrays),
                )
            except Exception:
                bit_pngs = []

        mrow: Dict[str, Any] = {
            "timestamp": _now_iso(),
            "run_name": job.run_name,
            "variant": job.variant_tag,
            "config": job.config_name,
            "seed": int(job.seed),
            "gpu_id": str(a.gpu_id),
            "return_code": int(rc),
            "elapsed_s": float(elapsed_s),
            "out_dir": job.out_dir,
            "runner_log": a.log_path,
            "requested_recon_type": "rmse",
            "active_recon_type": str(active_recon or ""),
            "requested_eval_mode": "rmse",
            "active_eval_mode": str(active_eval_mode or ""),
            "trainer_forced": "standard",
            "active_trainer": str(active_trainer or ""),
            "active_round_robin": ("" if active_rr is None else str(bool(active_rr))),
            "active_hard_mining": ("" if active_hm is None else str(bool(active_hm))),
            "active_encoder_gnn_num_layers": ("" if active_depth_a is None else str(active_depth_a)),
            "active_encoder_num_layers": ("" if active_depth_b is None else str(active_depth_b)),
            "active_encoder_depth": ("" if active_depth_c is None else str(active_depth_c)),
            "active_encoder_message_passing_steps": ("" if active_mp_steps is None else str(active_mp_steps)),
            "active_encoder_mp_steps": ("" if active_mp_steps2 is None else str(active_mp_steps2)),
            "active_encoder_temporal_graph_num_layers": ("" if active_temporal_layers is None else str(active_temporal_layers)),
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
            "example_bit_plots": ";".join(bit_pngs),
        }
        mrow["status"] = "ok" if (rc == 0 and ber_rows) else ("run_failed" if rc != 0 else "missing_eval")
        run_manifest.append(mrow)

        for r in ber_rows:
            per_ber_rows_all.append(
                {
                    "run_name": job.run_name,
                    "variant": job.variant_tag,
                    "config": job.config_name,
                    "seed": int(job.seed),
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

        if bit_plots_enabled and rc == 0:
            if bit_pngs:
                print(f"[BITPLOTS] {job.run_name}:")
                for p in bit_pngs[:10]:
                    print(f"  {p}")
            else:
                print(f"[BITPLOTS] {job.run_name}: no (T,32) arrays found in out_dir npz artifacts")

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
                        "variant": aj.job.variant_tag,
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

    # ------------------------------------------------------------------
    # Write global summaries
    # ------------------------------------------------------------------
    manifest_csv = os.path.join(out_root_abs, "depth_run_manifest.csv")
    per_ber_csv = os.path.join(out_root_abs, "depth_summary_per_ber_runs.csv")
    overall_csv = os.path.join(out_root_abs, "depth_summary_overall.csv")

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
                "run_name", "variant", "config", "seed", "gpu_id",
                "ber", "n_eval", "mean_rmse", "std_rmse", "min_rmse", "max_rmse",
            ]
            with open(per_ber_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in sorted(per_ber_rows_all, key=lambda x: (x["config"], x["variant"], x["run_name"], x["ber"])):
                    w.writerow(r)
    except Exception as e:
        print(f"[WARN] Failed writing {per_ber_csv}: {e}")

    try:
        if pd is not None and run_manifest:
            mf = pd.DataFrame(run_manifest)
            if "overall_rmse_mean_across_bers" in mf.columns:
                mf["overall_rmse_mean_across_bers"] = pd.to_numeric(mf["overall_rmse_mean_across_bers"], errors="coerce")
                og = mf.groupby(["config", "variant"], dropna=False)["overall_rmse_mean_across_bers"].agg(
                    n="count", mean="mean", std="std", min="min", max="max"
                ).reset_index()
                og.to_csv(overall_csv, index=False)
    except Exception as e:
        print(f"[WARN] Failed writing {overall_csv}: {e}")

    total_time = time.time() - t0
    print()
    print("=" * 100)
    print("[DONE] Depth ablation complete!")
    print("=" * 100)
    print(f"Results saved to: {out_root_abs}")
    print(f"Manifest: {manifest_csv}")
    print(f"Per-run per-BER: {per_ber_csv}")
    if os.path.isfile(overall_csv):
        print(f"Aggregated overall: {overall_csv}")
    print(f"Total time: {total_time/60.0:.1f} min ({total_time/3600.0:.2f} hr)")
    print()

    # Verification (best-effort)
    ok_loss = 0
    ok_tr = 0
    ok_rr_off = 0
    ok_hm_off = 0
    ok_eval = 0
    for r in run_manifest:
        if str(r.get("active_recon_type", "")).strip().lower() == "rmse":
            ok_loss += 1
        if str(r.get("active_trainer", "")).strip().lower() == "standard":
            ok_tr += 1
        if str(r.get("active_round_robin", "")).strip().lower() in ("false", "0", ""):
            ok_rr_off += 1
        if str(r.get("active_hard_mining", "")).strip().lower() in ("false", "0", ""):
            ok_hm_off += 1
        if str(r.get("active_eval_mode", "")).strip().lower() == "rmse":
            ok_eval += 1

    print("=" * 100)
    print("=== Verification (via effective_config.json, best-effort) ===")
    print("=" * 100)
    print(f"✓ loss.recon_type == rmse          : {ok_loss}/{len(run_manifest)} runs")
    print(f"✓ trainer == standard             : {ok_tr}/{len(run_manifest)} runs")
    print(f"✓ round_robin disabled            : {ok_rr_off}/{len(run_manifest)} runs")
    print(f"✓ hard_mining disabled            : {ok_hm_off}/{len(run_manifest)} runs")
    print(f"✓ eval_mode indicates rmse         : {ok_eval}/{len(run_manifest)} runs")
    print("=" * 100)


if __name__ == "__main__":
    main()
