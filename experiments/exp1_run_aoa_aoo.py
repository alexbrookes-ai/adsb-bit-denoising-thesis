#!/usr/bin/env python3
"""
experiments/exp1_run_aoa_aoo.py
----------------------------------------------------------------------

Exp1: AoA/AoO encoder variants (Exp0-style orchestrator, UPDATED 2026-02-06)

What this drop-in guarantees (NEW):
1) ALWAYS uses STANDARD TRAINER
   - Forces: training.trainer="standard", training.train_loop="standard"
   - Disables: round_robin, hard_mining (all known mirror keys)
   - Ignores wrapper rr/hm flags by design.

2) ALWAYS forces RMSE reconstruction loss
   - loss.recon_type="rmse" + common mirrors for runner compatibility.

3) Produces example plots like exp0 (optional via --generate_plots)
   - Uses one shared NPZ per BER (selected once) for fair comparisons.
   - For each successful run:
       <run_dir>/bitplots/bitview_BER{ber}.png
     showing:
       Noisy (top), Clean/Target (middle), Predicted (bottom)

Notes:
- Plots require the NPZ to contain: lat_u32 and clean_lat_u32.
- Uses best weights from: <run_dir>/ckpt/best.weights.h5
----------------------------------------------------------------------

Example run:
  rm -rf results/exp1_aoa_aoo_rmse_std && \
  TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
  python3 experiments/exp1_run_aoa_aoo.py \
    --out_root results/exp1_aoa_aoo_rmse_std \
    --epochs 5000 --batch_size 32 --max_train_windows 5000 \
    --repeats 5 --eval_n_per_ber 20 \
    --early_stop --early_stop_patience 10 --early_stop_restore_best \
    --generate_plots --gpus 0,1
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

import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None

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

# Current dataset layout
FORCED_CLEAN_DIR_REL = os.path.join("data", "Clean")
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

    # fallback to config keys if forced paths missing
    clean_dir = cfg.get("clean_dir") or (cfg.get("data", {}) or {}).get("clean_dir") or forced_clean
    noise_dir = (
        cfg.get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("noise_dir")
        or forced_noise
    )
    return os.path.abspath(clean_dir), os.path.abspath(noise_dir)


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


def _read_effective_trainer(out_dir: str) -> str:
    p = os.path.join(out_dir, "effective_config.json")
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tr = cfg.get("training", {}) or {}
        for k in ("trainer", "trainer_type", "train_loop", "mode"):
            v = tr.get(k, None)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    except Exception:
        return ""


def _read_effective_early_stop_enabled(out_dir: str) -> Optional[bool]:
    p = os.path.join(out_dir, "effective_config.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        es = cfg.get("early_stop", None)
        if isinstance(es, dict) and isinstance(es.get("enabled", None), bool):
            return bool(es["enabled"])

        tr = cfg.get("training", None)
        if isinstance(tr, dict):
            es2 = tr.get("early_stop", None)
            if isinstance(es2, dict) and isinstance(es2.get("enabled", None), bool):
                return bool(es2["enabled"])

        return None
    except Exception:
        return None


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
    ov.setdefault("training", {})

    # Trainer selection
    ov["training"]["trainer"] = "standard"
    ov["training"]["trainer_type"] = "standard"
    ov["training"]["train_loop"] = "standard"
    ov["training"]["mode"] = "standard"

    # Disable RR
    ov["training"]["round_robin"] = {"enabled": False}
    ov["training"].pop("round_robin_enabled", None)
    ov.pop("round_robin", None)

    # Disable HM (known mirrors)
    ov.pop("hard_mining", None)
    ov["training"]["hard_mining"] = False
    ov["training"]["hard_mining_enabled"] = False
    ov["training"]["use_hard_mining"] = False


# ----------------------------------------------------------------------
# Bit-plot utilities (ported from exp0)
# ----------------------------------------------------------------------
def _read_npz_u32_pair(npz_path: str, max_rows: int = 3600) -> Tuple[np.ndarray, np.ndarray]:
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
    u = np.asarray(u, dtype=np.uint32).reshape(-1)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    bits = ((u[:, None] >> shifts) & np.uint32(1)).astype(np.float32)
    return bits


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
        for _, val in out.items():
            try:
                arr = np.asarray(val)
                if arr.ndim == 3 and arr.shape[1] == win_T and arr.shape[2] == 32:
                    return arr
            except Exception:
                continue
        raise ValueError(f"Could not find reconstruction in dict keys: {list(out.keys())}")

    if isinstance(out, (tuple, list)):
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
        # bits_T32 is (T,32) where col 0 is bit0 (LSB)
        # display rows as bit31..0 (top..bottom)
        return bits_T32[:, ::-1].T  # (32,T)

    def _img_msb_first(bits_T32: _np.ndarray) -> _np.ndarray:
        # bits_T32 is (T,32) where col 0 is bit31 (MSB)
        return bits_T32.T

    noisy_bits = _np.asarray(noisy_bits, dtype=_np.float32)
    clean_bits = _np.asarray(clean_bits, dtype=_np.float32)
    pred_bits  = _np.asarray(pred_bits,  dtype=_np.float32)

    # Auto-detect pred bit order vs noisy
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
    # best-effort; default is 33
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

    with open(eff_cfg_path, "r", encoding="utf-8") as f:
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


def _generate_bit_plots_for_run(
    run_dir: str,
    ber_files: Dict[int, str],
    batch_size: int = 32,
    stride: int = 1,
    max_rows: int = 600,
) -> Dict[int, str]:
    print(f"\n[BITPLOTS] Generating for {run_dir}")

    model, window_T, _cfg2 = _load_model_with_weights(run_dir)

    plots_dir = os.path.join(run_dir, "bitplots")
    ensure_dirs(plots_dir)

    generated: Dict[int, str] = {}

    for ber, npz_path in sorted(ber_files.items()):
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
        generated[ber] = out_png
        print(f"[BITPLOTS] Saved: {out_png}")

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

    return generated


def _select_one_npz_per_ber(noise_dir: str, bers: List[int]) -> Dict[int, str]:
    """
    Deterministic selection: first sorted NPZ containing 'BER{ber}'.
    Must include lat_u32 + clean_lat_u32 for plot support.
    """
    noise_dir = os.path.abspath(noise_dir)
    out: Dict[int, str] = {}

    # gather all candidate npz once
    all_npz: List[str] = []
    for root, _, files in os.walk(noise_dir):
        for f in files:
            if f.endswith(".npz"):
                all_npz.append(os.path.join(root, f))
    all_npz = sorted(all_npz)

    for ber in bers:
        pat = f"BER{int(ber)}"
        cands = [p for p in all_npz if pat in os.path.basename(p)]
        if not cands:
            print(f"[WARN] No NPZ candidates found for BER{ber} under {noise_dir}")
            continue

        # pick first that has required keys
        chosen = ""
        for p in cands:
            try:
                with np.load(p) as z:
                    if "lat_u32" in z.files and "clean_lat_u32" in z.files:
                        chosen = p
                        break
            except Exception:
                continue

        if not chosen:
            print(f"[WARN] BER{ber}: NPZ exists but none with lat_u32+clean_lat_u32")
            continue

        out[int(ber)] = chosen
        print(f"[INFO] Plot example for BER{ber}: {os.path.basename(chosen)}")

    return out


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
    clean_dir_abs: str,
    noise_dir_abs: str,
    seed: int,
    epochs: int,
    batch_size: int,
    max_train_windows: Optional[int],
    bers: List[int],
    eval_n_per_ber: int,
    force_early_stop: Optional[bool],
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_restore_best: bool,
    ao_k: Optional[int] = None,
    ao_stride: Optional[int] = None,
) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}

    ov["run_name"] = str(run_name)
    ov["seed"] = int(seed)

    # ---------------- Loss: FORCE RMSE ----------------
    ov["loss"] = {
        "recon_type": "rmse",
        "loss_type": "rmse",
        "name": "rmse",
        "metric": "rmse",
        "objective": "rmse",
    }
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

    # ---------------- Training controls ----------------
    tr: Dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "balance_ber": True,
        "train_bers": [int(b) for b in bers],
    }
    if max_train_windows is not None:
        tr["max_train_windows"] = int(max_train_windows)

    ov["training"] = tr
    ov["epochs"] = int(epochs)
    ov["batch_size"] = int(batch_size)
    if max_train_windows is not None:
        ov["max_train_windows"] = int(max_train_windows)

    ov["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, epochs, seed)

    # ---------------- Evaluation: FORCE RMSE + stratified ----------------
    _apply_rmse_eval_flags(ov, eval_n_per_ber=int(eval_n_per_ber))

    # ---------------- Center-only semantics ----------------
    _apply_center_only_task_semantics(ov)

    # ---------------- Early stopping forcing (optional) ----------------
    # Use monitor that matches RMSE recon in updated runner
    monitor = "val_reconstruction_loss"
    if force_early_stop is not None:
        ov["early_stop"] = {
            "enabled": bool(force_early_stop),
            "monitor": monitor,
            "mode": "min",
            "patience": int(early_stop_patience),
            "min_delta": float(early_stop_min_delta),
            "restore_best_weights": bool(early_stop_restore_best),
        }
        ov.setdefault("training", {})
        ov["training"].setdefault("early_stop", {})
        if isinstance(ov["training"]["early_stop"], dict):
            ov["training"]["early_stop"].update(
                {
                    "enabled": bool(force_early_stop),
                    "monitor": monitor,
                    "mode": "min",
                    "patience": int(early_stop_patience),
                    "min_delta": float(early_stop_min_delta),
                    "restore_best_weights": bool(early_stop_restore_best),
                }
            )

    # ---------------- Force STANDARD TRAINER (critical requirement) ----------------
    _force_standard_trainer(ov)

    # ---------------- AoO knobs ----------------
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
        "--eval_n_per_ber",
        str(int(eval_n_per_ber)),
        "--batch_size",
        str(int(batch_size)),
    ]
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

    return ActiveJob(job=job, gpu_id=str(gpu_id), proc=p, start_ts=time.time(), log_path=log_path)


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


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Exp1 AoA/AoO orchestrator (RMSE + STANDARD trainer + exp0-style plots).")

    ap.add_argument("--configs_dir", default=CFG_DIR_DEFAULT, help="Configs directory (default: experiments/configs)")
    ap.add_argument("--runner", default=os.path.join("experiments", "exp_runner.py"), help="Path to exp_runner.py")
    ap.add_argument("--out_root", default=os.path.join("results", "exp1"), help="Output root for exp1 runs")

    # Training params
    ap.add_argument("--epochs", type=int, default=30, help="Max epochs (default: 30)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    ap.add_argument("--max_train_windows", type=int, default=256, help="Max training windows (default: 256)")

    # Eval
    ap.add_argument("--eval_n_per_ber", type=int, default=100, help="Stratified eval windows per BER (default: 100)")
    ap.add_argument("--train_bers", type=str, default="10,20,30,40", help="Comma-separated training BERs.")

    # Early stopping (wrapper-level forcing)
    ap.add_argument("--early_stop", action="store_true", help="Force-enable early stopping via config_override.")
    ap.add_argument("--no_early_stop", action="store_true", help="Force-disable early stopping via config_override.")
    ap.add_argument("--early_stop_patience", type=int, default=10, help="Early stop patience (default: 10)")
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Early stop min_delta (default: 0.0)")
    ap.add_argument("--early_stop_restore_best", action="store_true", help="Restore best weights (flag).")

    # AoO settings
    ap.add_argument("--ao_k", type=int, default=4, help="Superwindow count for AoO (default: 4)")
    ap.add_argument("--ao_stride", type=int, default=None, help="Superwindow stride for AoO (default: base receptive_field)")

    # Repeats / seed base
    ap.add_argument("--repeats", type=int, default=1, help="Independent repeats per model (default: 1)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; seed = seed_base + rep (default: 1337)")

    # Stages
    ap.add_argument("--skip_aoa", action="store_true", help="Skip AoA stage")
    ap.add_argument("--skip_aoo", action="store_true", help="Skip AoO stage")

    # Multi-GPU
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU ids (as seen by nvidia-smi).")
    ap.add_argument("--refresh_s", type=int, default=120, help="Dashboard refresh seconds (TTY only). Default 120.")
    ap.add_argument("--tail_lines", type=int, default=40, help="Tail lines shown per running job. Default 40.")
    ap.add_argument("--dry_run", action="store_true", help="Create overrides and print plan, but do not execute.")

    # Plots
    ap.add_argument("--generate_plots", action="store_true", help="Generate exp0-style bit plots for each run")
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

    # Load base.yaml (for receptive_field default)
    base_cfg = load_yaml(base_yaml) or {}
    base_rf = int(base_cfg.get("receptive_field", 33))
    ao_stride = int(args.ao_stride) if args.ao_stride is not None else int(base_rf)

    # GPU list
    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip() != ""]
    if not gpu_ids:
        gpu_ids = ["0"]

    # Training BERs
    bers = [int(x.strip()) for x in str(args.train_bers).split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --train_bers: {args.train_bers}")

    # Runner info (only used for optional AoO flags)
    ri = _get_runner_info(runner_py, sys.executable)

    # Infer forced dirs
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

    # Shared files for plots
    ber_files_for_plots: Dict[int, str] = {}
    if bool(args.generate_plots):
        ber_files_for_plots = _select_one_npz_per_ber(noise_dir_abs, bers)
        if not ber_files_for_plots:
            print("[WARN] --generate_plots set but no suitable NPZs found for plotting; plots will be skipped.")

    # Decide if we are forcing early stopping via overrides
    force_early_stop: Optional[bool] = None
    if bool(args.early_stop):
        force_early_stop = True
    elif bool(args.no_early_stop):
        force_early_stop = False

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
                clean_dir_abs=clean_dir_abs,
                noise_dir_abs=noise_dir_abs,
                seed=seed,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                max_train_windows=int(args.max_train_windows) if args.max_train_windows is not None else None,
                bers=bers,
                eval_n_per_ber=int(args.eval_n_per_ber),
                force_early_stop=force_early_stop,
                early_stop_patience=int(args.early_stop_patience),
                early_stop_min_delta=float(args.early_stop_min_delta),
                early_stop_restore_best=bool(args.early_stop_restore_best),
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
    print("EXP1 (AoA/AoO) - RMSE + STANDARD trainer + exp0-style plots")
    print("=" * 90)
    print(f"[INFO] Runner: {ri.runner_path}")
    print(f"[INFO] GPUs: {gpu_ids} (parallel slots={len(gpu_ids)})")
    print(f"[INFO] out_root: {out_root_abs}")
    print(f"[INFO] FORCED clean_dir: {clean_dir_abs}")
    print(f"[INFO] FORCED noise_dir: {noise_dir_abs}")
    print(f"[INFO] train_bers: {bers}")
    print(f"[INFO] epochs(max)={int(args.epochs)} batch_size={int(args.batch_size)} max_train_windows={int(args.max_train_windows)}")
    print(f"[INFO] TRAINER FORCED: standard (no RR, no HM)")
    print(f"[INFO] loss.recon_type=rmse (forced)")
    if force_early_stop is None:
        print("[INFO] early_stop: not forced by wrapper (runner/config decides)")
    else:
        print(f"[INFO] early_stop forced by wrapper: {force_early_stop} (patience={args.early_stop_patience}, restore_best={bool(args.early_stop_restore_best)})")
    print(f"[INFO] eval: stratified per BER, metric=RMSE, n_per_ber={int(args.eval_n_per_ber)}")
    print(f"[INFO] AoO: ao_k={int(args.ao_k)} ao_stride={int(ao_stride)} (only for *_aoo runs)")
    print(f"[INFO] generate_plots={bool(args.generate_plots)} (examples found={len(ber_files_for_plots)})")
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
                    print("         last: <no output yet>")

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

        active_recon = _read_effective_recon_type(job.out_dir)
        active_tr = _read_effective_trainer(job.out_dir)
        active_es = _read_effective_early_stop_enabled(job.out_dir)

        # Plots (after successful run)
        plots_generated = 0
        plot_bers = ""
        if bool(args.generate_plots) and rc == 0 and ber_files_for_plots:
            try:
                plot_paths = _generate_bit_plots_for_run(
                    run_dir=job.out_dir,
                    ber_files=ber_files_for_plots,
                    batch_size=int(args.plot_batch_size),
                    stride=int(args.plot_stride),
                    max_rows=int(args.plot_max_rows),
                )
                plots_generated = int(len(plot_paths))
                plot_bers = ",".join(str(b) for b in sorted(plot_paths.keys()))
            except Exception as e:
                print(f"[WARN] Plot generation failed for {job.run_name}: {e}")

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
            "trainer_forced": "standard",
            "active_trainer_field": str(active_tr or ""),
            "early_stop_forced": (None if force_early_stop is None else bool(force_early_stop)),
            "active_early_stop_enabled": ("" if active_es is None else str(bool(active_es))),
            "overall_rmse_mean_across_bers": float(overall_rmse) if math.isfinite(overall_rmse) else float("nan"),
            "plots_generated": int(plots_generated),
            "plot_bers": str(plot_bers),
        }

        mrow["status"] = "ok" if (rc == 0 and ber_rows) else ("run_failed" if rc != 0 else "missing_eval")
        run_manifest.append(mrow)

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

    # Write manifests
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

    total_time = time.time() - t0
    print()
    print("=" * 90)
    print("[DONE] Exp1 complete!")
    print("=" * 90)
    print(f"Results saved to: {out_root_abs}")
    print(f"Manifest: {manifest_csv}")
    print(f"Per-run per-BER: {per_ber_csv}")
    print(f"Total time: {total_time/60.0:.1f} min ({total_time/3600.0:.2f} hr)")
    print()

    # Quick verification
    ok_loss = 0
    for r in run_manifest:
        if str(r.get("active_recon_type", "")).lower() == "rmse":
            ok_loss += 1
    print("=" * 90)
    print("=== Verification (via effective_config.json) ===")
    print("=" * 90)
    print(f"✓ loss.recon_type == rmse : {ok_loss}/{len(run_manifest)} runs")
    print("✓ trainer forced          : standard (by override)")
    print("=" * 90)


if __name__ == "__main__":
    main()
