#!/usr/bin/env python3
"""
experiments/exp5_compare_z128_models.py
----------------------------------------------------------------------
Compare multiple trained runs on the SAME trajectory files.
BIT-PLOT & SIGNAL DIAGNOSTIC EDITION (2026-02-16)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import glob
import gc
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Any

import numpy as np
import tensorflow as tf
import h5py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# -----------------------------
# Utilities
# -----------------------------

def _read_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))

def _looks_like_logits(x: np.ndarray) -> bool:
    finite = x[np.isfinite(x)]
    if finite.size == 0: return False
    return (np.percentile(finite, 1) < -0.05) or (np.percentile(finite, 99) > 1.05)

# -----------------------------
# Robust Bit Conversion
# -----------------------------

def _to_bits_32(arr: np.ndarray) -> np.ndarray:
    """Converts input (uint32 or bit-matrix) to (T, 32) bit matrix."""
    a = np.asarray(arr)
    if a.ndim >= 3: a = a[0]
    a = np.squeeze(a)
    # Case: Already a bit matrix
    if a.ndim == 2 and (a.shape[1] == 32 or a.shape[0] == 32):
        if a.shape[0] == 32 and a.shape[1] != 32: a = a.T
        return (a > 0.5).astype(np.uint8)
    # Case: uint32 stream
    if a.ndim == 1:
        u = a.view(np.uint32) if a.dtype == np.float32 else a.astype(np.uint32)
        # MSB (bit 31) to LSB (bit 0)
        weights = (1 << np.arange(31, -1, -1, dtype=np.uint32))
        return ((u[:, None] & weights[None, :]) != 0).astype(np.uint8)
    raise ValueError(f"Shape {a.shape} not convertible to 32-bit stream.")

def _bits_to_float32(bits: np.ndarray) -> np.ndarray:
    """Packs (T, 32) bit matrix back into float32 signal."""
    b = (np.asarray(bits) > 0.5).astype(np.uint32)
    weights = (1 << np.arange(31, -1, -1, dtype=np.uint32))
    packed = (b * weights[None, :]).sum(axis=1, dtype=np.uint32)
    return packed.view(np.float32)

# -----------------------------
# Positional Injector
# -----------------------------

def _inject_weights_positional(model, h5_path: Path):
    print(f"[INJECTOR] Global Scavenger Mapping: {h5_path.name}")
    target_weights = model.get_weights()
    target_shapes = [w.shape for w in target_weights]
    
    h5_candidates = []
    with h5py.File(h5_path, 'r') as f:
        def scavenger_callback(name, obj):
            if isinstance(obj, h5py.Dataset) and len(obj.shape) > 0:
                h5_candidates.append(obj[:])
        
        if 'model_weights' in f:
            f['model_weights'].visititems(scavenger_callback)
        else:
            f.visititems(scavenger_callback)

    final_weights = []
    matched_indices = set()
    matched_count = 0

    for i, t_shape in enumerate(target_shapes):
        found = False
        for j, candidate in enumerate(h5_candidates):
            if j not in matched_indices and candidate.shape == t_shape:
                final_weights.append(candidate)
                matched_indices.add(j)
                matched_count += 1
                found = True
                break
        if not found:
            final_weights.append(target_weights[i])
            print(f"    [SKIP] Variable {i}: No match for shape {t_shape}")

    model.set_weights(final_weights)
    print(f"[INJECTOR] Successfully scavenged {matched_count}/{len(target_weights)} variables.")
    return matched_count

# -----------------------------
# Visualizers
# -----------------------------

def save_bit_plot(nb, cb, raw_p, pb, out_path, title, max_t):
    """Produces the 4-panel bit logic heatmap."""
    t_plot = min(len(nb), max_t)
    fig, axes = plt.subplots(4, 1, figsize=(18, 12), sharex=True)
    # Transpose to (32, T) so y-axis is bit index
    layers = [nb[:t_plot].T, cb[:t_plot].T, raw_p[:t_plot].T, pb[:t_plot].T]
    lbls = ["Noisy Input (u32)", "Clean Target (u32)", "Raw Prediction (Soft)", "Scaled Prediction (Hard)"]
    
    for ax, data, lbl in zip(axes, layers, lbls):
        ax.imshow(data, aspect='auto', interpolation='nearest', cmap='gnuplot2', vmin=0, vmax=1)
        ax.set_title(lbl)
        ax.set_ylabel("Bit 0-31")
    
    plt.xlabel("Time (Samples)")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_signal_plot(nb, cb, pb, out_path, title, max_t):
    """Produces the 3-panel floating point signal comparison."""
    t_plot = min(len(nb), max_t)
    sn = _bits_to_float32(nb[:t_plot])
    sc = _bits_to_float32(cb[:t_plot])
    sp = _bits_to_float32(pb[:t_plot])
    
    fig, axes = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
    axes[0].plot(sn, color='red', alpha=0.6, label="Noisy")
    axes[1].plot(sc, color='green', alpha=0.8, label="Target")
    axes[2].plot(sp, color='blue', alpha=0.8, label="Recovered")
    
    titles = ["Noisy Signal (Converted)", "Clean Target", "Recovered Prediction"]
    for ax, t in zip(axes, titles):
        ax.set_title(t)
        ax.grid(True, alpha=0.3)
    
    plt.xlabel("Time (Samples)")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

# -----------------------------
# Main Logic
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", type=str, required=True)
    ap.add_argument("--pattern", type=str, default="*_z128_r*")
    ap.add_argument("--noise_dir", type=str, required=True)
    ap.add_argument("--clean_dir", type=str, required=True)
    ap.add_argument("--files", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--plot_max_rows", type=int, default=1000) # Default view narrowed for bit clarity
    args = ap.parse_args()

    runs_root = Path(args.runs_root).resolve()
    noise_dir = Path(args.noise_dir).resolve()
    clean_dir = Path(args.clean_dir).resolve()
    out_dir = Path(args.out_dir or (runs_root / "_compare_z128")).resolve()
    files = [f.strip() for f in args.files.split(",") if f.strip()]
    _ensure_dir(out_dir)

    run_dirs = sorted([Path(p) for p in glob.glob(str(runs_root / args.pattern)) if Path(p).is_dir()])
    
    for run_dir in run_dirs:
        print(f"\n[RUN] {run_dir.name}")
        cfg_path = next((run_dir / c for c in ["effective_config.json", "config_override.json"] if (run_dir / c).exists()), None)
        if not cfg_path: continue
        cfg = _read_json(cfg_path)
        win_len = int(cfg.get("input_shape", [0, 0])[0])
        
        try:
            from models.vae_builder import build_vae
            model = build_vae(cfg)
            dummy_x = tf.zeros((1, win_len, 32))
            try: _ = model({"x_in": dummy_x}, training=False)
            except: _ = model(dummy_x, training=False)
            
            w_path = sorted((run_dir / "ckpt").glob("*.h5"), key=os.path.getmtime)[-1]
            _inject_weights_positional(model, w_path)
        except Exception as e:
            print(f"[ERROR] Skip {run_dir.name}: {e}"); continue

        run_out = out_dir / run_dir.name
        _ensure_dir(run_out)

        for fname in files:
            print(f"  [FILE] {fname}")
            try:
                n_path = noise_dir / fname
                noise_npz = np.load(n_path, allow_pickle=True)
                
                nk = "lat_u32" if "lat_u32" in noise_npz else list(noise_npz.keys())[0]
                ck = "clean_lat_u32" if "clean_lat_u32" in noise_npz else list(noise_npz.keys())[1]
                
                nb = _to_bits_32(noise_npz[nk])
                cb = _to_bits_32(noise_npz[ck])
                T = min(len(nb), len(cb))
                nb, cb = nb[:T], cb[:T]

                r = win_len // 2
                xp = np.pad(nb, ((r, r), (0, 0)), mode="constant")
                win = np.array([xp[i:i+win_len] for i in range(T)])
                
                preds = []
                for i in range(0, T, args.batch_size):
                    batch = win[i:i+args.batch_size]
                    out = model({"x_in": batch}, training=False)
                    if isinstance(out, dict): out = list(out.values())[0]
                    if isinstance(out, (list, tuple)): out = out[0]
                    if out.ndim == 3: out = out[:, out.shape[1]//2, :]
                    preds.append(out)
                
                raw_p = np.concatenate(preds, axis=0)
                # Soft probabilities for panel 3
                soft_p = _sigmoid(raw_p) if _looks_like_logits(raw_p) else np.clip(raw_p, 0, 1)
                # Hard bits for panel 4
                pb = (soft_p > 0.5).astype(np.uint8)
                
                stem = Path(fname).stem
                
                # Plot 1: Bit Logic
                save_bit_plot(nb, cb, soft_p, pb, 
                              run_out / f"{stem}_bits.png", 
                              f"{run_dir.name} | Bits", args.plot_max_rows)
                
                # Plot 2: Real Signal
                save_signal_plot(nb, cb, pb, 
                                 run_out / f"{stem}_signal.png", 
                                 f"{run_dir.name} | Signal", args.plot_max_rows)
                
                print(f"    [SAVED] {stem}_bits.png & {stem}_signal.png")
                
            except Exception as e:
                print(f"    [FAIL] {fname}: {e}")

        tf.keras.backend.clear_session(); gc.collect()

if __name__ == "__main__":
    main()