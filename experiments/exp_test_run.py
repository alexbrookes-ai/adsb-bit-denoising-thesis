#!/usr/bin/env python3
"""
experiments/exp_test_run.py
----------------------------------------------------------------------

Pipeline test:
  1) Run experiments/exp_runner.py
  2) Verify eval artifacts
  3) Pick one BER NPZ
  4) Build model + load best weights
  5) Predict (center-stitch) and save bitview PNG

DROP-IN (updated 2026-02-03)

Fixes:
- Accepts --window for backward-compat CLI
- If effective_config.json is missing input_shape, injects input_shape=[window,32]
- Ensures repo root is on sys.path so imports like models.* work
- Uses NPZ schema lat_u32 + clean_lat_u32 (repo-native)
- FIXED: Uses the TRAINED window size from effective_config, not CLI override
- FIXED: Uses model() directly instead of model.predict() to avoid structure mismatch
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import yaml
except Exception:
    yaml = None


# -------------------------
# Paths / globals
# -------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results"
DEFAULT_PIPELINE_DIR = DEFAULT_RESULTS_ROOT / "exp_test_pipeline"

# Fix: allow "import models.*" when launched as experiments/exp_test_run.py
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# -------------------------
# Small utilities
# -------------------------
def _mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_json(p: Path) -> Dict[str, Any]:
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(p: Path, obj: Dict[str, Any]) -> None:
    _mkdir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def _tail_text(p: Path, n_lines: int = 120) -> str:
    if not p.exists():
        return ""
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n_lines:])
    except Exception:
        return ""


# -------------------------
# Pairing helpers
# -------------------------
_BER_RE = re.compile(r"BER(\d{2})(?:\D|$)", re.IGNORECASE)


def _parse_ber(filename: str) -> Optional[int]:
    m = _BER_RE.search(filename)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _strip_noise_suffix(filename: str) -> str:
    name = filename
    for suf in (".csv.gz", ".gz", ".npz", ".csv"):
        if name.endswith(suf):
            name = name[: -len(suf)]
            break
    name = re.sub(r"_(?:mixed|uniform|burst)_BER\d{2}$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"_BER\d{2}$", "", name, flags=re.IGNORECASE)
    return name


def _resolve_clean_csv_best_effort(noisy_npz: Path, clean_dir: Path) -> Optional[Path]:
    base = _strip_noise_suffix(noisy_npz.name)

    cand = clean_dir / f"{base}.csv_clean.gz"
    if cand.exists():
        return cand

    matches = sorted(clean_dir.glob(f"{base}*.csv_clean.gz"))
    if matches:
        return matches[0]

    parts = base.split("_")
    for k in range(len(parts) - 1, 2, -1):
        stem2 = "_".join(parts[:k])
        cand2 = clean_dir / f"{stem2}.csv_clean.gz"
        if cand2.exists():
            return cand2
        matches2 = sorted(clean_dir.glob(f"{stem2}*.csv_clean.gz"))
        if matches2:
            return matches2[0]

    return None


# -------------------------
# NPZ readers (repo schema)
# -------------------------
def _read_npz_u32_pair(npz_path: Path, max_rows: int = 3600) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(str(npz_path)) as z:
        files = set(z.files)
        if "lat_u32" not in files:
            raise ValueError(f"[NPZ] missing 'lat_u32': {npz_path} (has {sorted(files)})")
        if "clean_lat_u32" not in files:
            raise ValueError(f"[NPZ] missing 'clean_lat_u32': {npz_path} (has {sorted(files)})")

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


# -------------------------
# Windowing / inference
# -------------------------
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
    """
    Robustly extract the reconstruction tensor from various model output formats.
    
    Handles:
    - Direct numpy array: shape (B, T, 32)
    - Dict with keys like 'recon_x', 'reconstruction', 'output', etc.
    - Tuple/list where first element is the reconstruction
    """
    # Case 1: Already a numpy array
    if isinstance(out, np.ndarray):
        return out
    
    # Case 2: Dictionary output
    if isinstance(out, dict):
        # Try common reconstruction key names
        for key in ['recon_x', 'reconstruction', 'decoded', 'output', 'x_recon']:
            if key in out:
                return np.asarray(out[key])
        
        # If no known key, try to find array with correct shape
        for key, val in out.items():
            try:
                arr = np.asarray(val)
                if arr.ndim == 3 and arr.shape[1] == win_T and arr.shape[2] == 32:
                    print(f"[INFO] Using model output key '{key}' as reconstruction")
                    return arr
            except:
                continue
        
        # Last resort: return first value that's array-like
        for key, val in out.items():
            try:
                arr = np.asarray(val)
                if arr.ndim == 3:
                    print(f"[WARN] Using model output key '{key}' (shape {arr.shape}) - may not be reconstruction")
                    return arr
            except:
                continue
        
        raise ValueError(f"Could not find reconstruction in dict output with keys: {list(out.keys())}")
    
    # Case 3: Tuple or list output
    if isinstance(out, (tuple, list)):
        # Try first element
        if len(out) > 0:
            try:
                arr = np.asarray(out[0])
                if arr.ndim == 3:
                    return arr
            except:
                pass
        
        # Try to find correct shape in any element
        for i, elem in enumerate(out):
            try:
                arr = np.asarray(elem)
                if arr.ndim == 3 and arr.shape[1] == win_T and arr.shape[2] == 32:
                    print(f"[INFO] Using model output element {i} as reconstruction")
                    return arr
            except:
                continue
        
        raise ValueError(f"Could not find reconstruction in tuple/list output with {len(out)} elements")
    
    # Unknown format
    raise ValueError(f"Unknown model output format: {type(out)}")


def _predict_bits_center_stitch(model, noisy_bits: np.ndarray, *, win_T: int, batch_size: int, stride: int) -> np.ndarray:
    windows = _make_center_windows(noisy_bits, win_T=win_T)
    idx = np.arange(0, windows.shape[0], max(int(stride), 1), dtype=np.int64)
    windows_s = windows[idx]

    half = win_T // 2
    pred_bits = np.zeros_like(noisy_bits, dtype=np.float32)

    n = int(windows_s.shape[0])
    for i0 in range(0, n, int(batch_size)):
        xb = windows_s[i0:i0 + int(batch_size)]

        # Call model directly (not .predict()) to avoid structure mismatch issues
        # This is more direct and works better with VAE models that return dicts
        out = model(xb, training=False)

        # Extract reconstruction using robust method
        recon = _extract_reconstruction_from_output(out, win_T)
        recon = np.asarray(recon)
        
        if recon.ndim != 3 or recon.shape[1] != win_T or recon.shape[2] != 32:
            raise RuntimeError(f"Unexpected recon shape {recon.shape}, expected (B,{win_T},32)")

        centers = recon[:, half, :]
        pred_bits[idx[i0:i0 + centers.shape[0]]] = centers.astype(np.float32, copy=False)

    if stride > 1:
        last = pred_bits[idx[0]].copy()
        idx_set = set(idx.tolist())
        for t in range(pred_bits.shape[0]):
            if t in idx_set:
                last = pred_bits[t].copy()
            else:
                pred_bits[t] = last

    return (pred_bits > 0.5).astype(np.float32)


# -------------------------
# Visualization
# -------------------------
def _save_bitview_png(noisy_bits: np.ndarray, clean_bits: np.ndarray, pred_bits: np.ndarray, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _prep(b):
        b = np.asarray(b, dtype=np.float32)
        return np.flipud(b.T)  # (32,T), bit 31 at top

    A = _prep(noisy_bits)
    B = _prep(clean_bits)
    C = _prep(pred_bits)

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), dpi=150, constrained_layout=True)

    axes[0].imshow(A, aspect="auto", interpolation="nearest")
    axes[0].set_title("Noisy (bit-view)")

    axes[1].imshow(B, aspect="auto", interpolation="nearest")
    axes[1].set_title("Clean/Target (bit-view)")

    axes[2].imshow(C, aspect="auto", interpolation="nearest")
    axes[2].set_title("Predicted (bit-view, center-stitch)")

    for ax in axes:
        ax.set_ylabel("bit (31..0)")
        ax.set_xlabel("t")

    _mkdir(out_png.parent)
    fig.savefig(out_png)
    plt.close(fig)


# -------------------------
# Model rebuild + weight load
# -------------------------
def _find_best_weights(run_dir: Path) -> Path:
    cand = run_dir / "ckpt" / "best.weights.h5"
    if cand.exists():
        return cand
    w = sorted(run_dir.rglob("*.weights.h5"))
    if w:
        return w[0]
    raise RuntimeError(f"Could not find weights in run_dir: {run_dir}")


def _extract_trained_window_size(cfg: Dict[str, Any]) -> int:
    """
    Extract the window size the model was actually trained with.
    Check multiple possible locations in the config.
    """
    # Check input_shape first
    if "input_shape" in cfg and isinstance(cfg["input_shape"], (list, tuple)) and len(cfg["input_shape"]) >= 1:
        return int(cfg["input_shape"][0])
    
    # Check model.input_shape
    if "model" in cfg and "input_shape" in cfg["model"]:
        ishape = cfg["model"]["input_shape"]
        if isinstance(ishape, (list, tuple)) and len(ishape) >= 1:
            return int(ishape[0])
    
    # Check encoder.input_shape
    if "encoder" in cfg and "input_shape" in cfg["encoder"]:
        ishape = cfg["encoder"]["input_shape"]
        if isinstance(ishape, (list, tuple)) and len(ishape) >= 1:
            return int(ishape[0])
    
    # Fallback to common default
    print("[WARN] Could not find trained window size in config, defaulting to 33")
    return 33


def _normalize_cfg_for_build(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure build_vae() gets required fields even if effective_config.json omits them.
    IMPORTANT: This does NOT change the window size - it uses what's in the config.
    """
    out = dict(cfg)

    # Ensure input_shape exists with proper format
    if "input_shape" not in out or not isinstance(out.get("input_shape"), (list, tuple)) or len(out["input_shape"]) < 2:
        # Extract from config or use default
        window_T = _extract_trained_window_size(cfg)
        out["input_shape"] = [int(window_T), 32]
        print(f"[INFO] Set input_shape to [{window_T}, 32] from config")
    else:
        print(f"[INFO] Using input_shape from config: {out['input_shape']}")

    if "model_type" not in out:
        # Many configs use model.model_type or encoder variants; default to cfg top-level if absent.
        out["model_type"] = str(out.get("model", {}).get("type", out.get("model_type", "cnn")))

    return out


def _load_model_with_weights(run_dir: Path) -> Tuple[Any, Dict[str, Any]]:
    """
    Load model and weights with proper initialization.
    
    CRITICAL: Uses the window size from the TRAINED model's config, not CLI args.
    The model must be built with the same architecture it was trained with.
    """
    eff = run_dir / "effective_config.json"
    if not eff.exists():
        raise RuntimeError(f"Missing effective_config.json: {eff}")

    cfg = _read_json(eff)
    cfg2 = _normalize_cfg_for_build(cfg)
    
    # Get the actual trained window size
    trained_window_T = int(cfg2["input_shape"][0])
    print(f"[MODEL] Building model with TRAINED window size T={trained_window_T}")

    from models.vae_builder import build_vae  # repo-native
    model = build_vae(cfg2)

    # Initialize model properly before loading weights
    dummy = np.zeros((1, trained_window_T, 32), dtype=np.float32)
    
    print("[MODEL] Initializing model in training mode...")
    _ = model(dummy, training=True)
    
    print("[MODEL] Initializing model in inference mode...")
    _ = model(dummy, training=False)
    
    print(f"[MODEL] Explicitly building model with input_shape=(None, {trained_window_T}, 32)...")
    model.build(input_shape=(None, trained_window_T, 32))
    
    # Now load weights
    weights_path = _find_best_weights(run_dir)
    print(f"[MODEL] Loading weights from: {weights_path}")
    model.load_weights(str(weights_path))
    print("[MODEL] Weights loaded successfully!")

    return model, cfg2


# -------------------------
# Runner invocation
# -------------------------
def _run_exp_runner(cfg_path: Path, pipeline_dir: Path, args: argparse.Namespace) -> Tuple[int, Path, Path]:
    _mkdir(pipeline_dir)

    override_json = pipeline_dir / "config_override.json"
    runner_log = pipeline_dir / "runner_stdout.log"

    print(f"[INFO] override_json={override_json}")

    override: Dict[str, Any] = {}
    override.setdefault("paths", {})
    override["paths"]["noise_dir"] = "data/Train_Validation"
    override["paths"]["clean_dir"] = "data/Clean"

    override.setdefault("training", {})
    override["training"]["early_stop"] = True
    override["training"]["early_stop_patience"] = int(args.early_stop_patience)
    override["training"]["early_stop_min_delta"] = 0.0
    override["training"]["early_stop_restore_best"] = 1 if bool(args.early_stop_restore_best) else 0

    _write_json(override_json, override)

    run_name = "cnn_hm_es_pipeline"
    cmd = [
        str(REPO_ROOT / "experiments" / "exp_runner.py"),
        "--config", str(cfg_path),
        "--config_override", str(override_json),
        "--run_name", run_name,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--max_train_windows", str(args.max_train_windows),
        "--eval_n_per_ber", "2",
        "--early_stop_monitor", "val_reconstruction_loss",
        "--early_stop_patience", str(args.early_stop_patience),
        "--early_stop_min_delta", "0.0",
        "--early_stop_restore_best", "1" if bool(args.early_stop_restore_best) else "0",
    ]

    # Optional: pass ao params if your runner uses them
    if args.ao_k is not None:
        cmd += ["--ao_k", str(args.ao_k)]
    if args.ao_stride is not None:
        cmd += ["--ao_stride", str(args.ao_stride)]

    if args.hard_mining:
        cmd += [
            "--hard_mining",
            "--hm_k_candidates", str(args.hm_k_candidates),
            "--hm_n_selected", str(args.hm_n_selected),
            "--hm_turns_per_epoch", str(args.hm_turns_per_epoch),
            "--hm_hard_frac", str(args.hm_hard_frac),
            "--hm_score_loss", str(args.hm_score_loss),
            "--hm_huber_delta", str(args.hm_huber_delta),
            "--hm_ignore_top_frac", "0.0",
            "--hm_warmup_steps", str(args.hm_warmup_steps),
            "--hm_turns_before_reload", str(args.hm_turns_before_reload),
        ]

    print("[CMD] /usr/bin/python3 -u " + " ".join(cmd))

    with runner_log.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            ["/usr/bin/python3", "-u"] + cmd,
            cwd=str(REPO_ROOT),
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
        )
        rc = proc.wait()

    print(f"[INFO] exp_runner return_code={rc}")
    if rc != 0:
        print("\n[RUNNER LOG TAIL]\n" + _tail_text(runner_log, n_lines=160))

    run_dir = REPO_ROOT / "results" / "exp1" / run_name
    return rc, run_dir, runner_log


# -------------------------
# Main
# -------------------------
def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True, type=str)
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_train_windows", type=int, default=256)

    # NOTE: --window is now IGNORED for weight loading - we use the trained model's window size
    ap.add_argument("--window", type=int, default=None, help="IGNORED - window size comes from trained model config")
    ap.add_argument("--ao_k", type=int, default=None)
    ap.add_argument("--ao_stride", type=int, default=None)

    ap.add_argument("--early_stop_patience", type=int, default=10)
    ap.add_argument("--early_stop_restore_best", action="store_true")

    ap.add_argument("--hard_mining", action="store_true")
    ap.add_argument("--hm_k_candidates", type=int, default=128)
    ap.add_argument("--hm_n_selected", type=int, default=32)
    ap.add_argument("--hm_turns_per_epoch", type=int, default=8)
    ap.add_argument("--hm_hard_frac", type=float, default=0.25)
    ap.add_argument("--hm_score_loss", type=str, default="huber")
    ap.add_argument("--hm_huber_delta", type=float, default=1.0)
    ap.add_argument("--hm_warmup_steps", type=int, default=0)
    ap.add_argument("--hm_turns_before_reload", type=int, default=1)

    ap.add_argument("--test_ber", type=int, default=10)
    ap.add_argument("--stride", type=int, default=1)

    args = ap.parse_args()

    cfg_path = (REPO_ROOT / args.config).resolve()
    pipeline_dir = DEFAULT_PIPELINE_DIR

    if pipeline_dir.exists():
        shutil.rmtree(pipeline_dir, ignore_errors=True)
    _mkdir(pipeline_dir)

    # 1) Run exp_runner
    rc, run_dir, runner_log = _run_exp_runner(cfg_path, pipeline_dir, args)
    if rc != 0:
        raise RuntimeError(f"exp_runner failed with return code {rc} (see {runner_log})")

    # 2) Validate eval artifact exists
    per_ber = run_dir / "eval_per_ber.csv"
    if not per_ber.exists():
        raise RuntimeError(f"Missing eval_per_ber.csv at: {per_ber}")
    print(f"[OK] Found eval_per_ber.csv: {per_ber}")
    print(f"[INFO] Using run_dir={run_dir}")

    # 3) Choose a BER NPZ
    noise_dir = REPO_ROOT / "data" / "Train_Validation"
    npzs = sorted([p for p in noise_dir.glob("*.npz") if _parse_ber(p.name) == int(args.test_ber)])
    if not npzs:
        raise RuntimeError(f"No noisy NPZ files found for BER{args.test_ber} in {noise_dir}")
    noisy_npz = npzs[0]

    clean_dir = REPO_ROOT / "data" / "Clean"
    clean_csv = _resolve_clean_csv_best_effort(noisy_npz, clean_dir)

    print(f"[TEST] noisy_npz={noisy_npz}")
    if clean_csv is not None:
        print(f"[TEST] clean_csv={clean_csv}")
    else:
        print("[TEST] clean_csv=None (continuing; NPZ contains embedded clean)")

    # 4) Read NPZ u32 pairs
    noisy_u32, clean_u32 = _read_npz_u32_pair(noisy_npz, max_rows=3600)
    noisy_bits = _u32_to_bits_T32(noisy_u32)
    clean_bits = _u32_to_bits_T32(clean_u32)

    # 5) Build model + load weights (uses TRAINED window size from config)
    print("\n[LOADING MODEL]")
    model, cfg2 = _load_model_with_weights(run_dir=run_dir)
    
    # The window size for inference MUST match what the model was trained with
    win_T = int(cfg2["input_shape"][0])
    print(f"[INFO] Using window size T={win_T} for inference (from trained model)\n")

    # 6) Predict
    print("[RUNNING INFERENCE]")
    pred_bits = _predict_bits_center_stitch(
        model,
        noisy_bits,
        win_T=win_T,
        batch_size=int(args.batch_size),
        stride=int(args.stride),
    )

    pred_u32 = _pack_bits_T32_to_u32(pred_bits)

    # 7) Save outputs
    out_png = pipeline_dir / f"bitview_BER{args.test_ber}.png"
    _save_bitview_png(noisy_bits, clean_bits, pred_bits, out_png)
    print(f"[OK] Wrote: {out_png}")

    out_npz = pipeline_dir / f"pred_BER{args.test_ber}.npz"
    np.savez_compressed(
        out_npz,
        noisy_u32=noisy_u32,
        clean_u32=clean_u32,
        pred_u32=pred_u32,
        noisy_bits=noisy_bits.astype(np.float32),
        clean_bits=clean_bits.astype(np.float32),
        pred_bits=pred_bits.astype(np.float32),
    )
    print(f"[OK] Wrote: {out_npz}")

    print("[DONE] exp_test_run pipeline completed successfully.")


if __name__ == "__main__":
    main()