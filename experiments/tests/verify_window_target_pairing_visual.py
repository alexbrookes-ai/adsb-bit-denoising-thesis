#!/usr/bin/env python3
"""
experiments/tools/bit_pairing_audit.py
----------------------------------------------------------------------
NO TRAINING.

Visualize (input_window, target) pairings as bit matrices.

Outputs a PNG with panels:
  - X bits (input window)   : T x bits
  - Y bits (target)         : either T x bits or 1 x bits
  - XOR (X ^ Y)             : difference view

Also prints per-sample Hamming distance stats.

This script tries to extract (x,y) from:
  - FileDiscovery.get_train_data()
  - FileDiscovery.get_init_data()
  - any dataset-like object in those bundles

Run:
  python3 experiments/tools/bit_pairing_audit.py --config <cfg.yaml> --run_name bit_audit_tmp
"""

from __future__ import annotations

import os
import sys
import argparse
from typing import Any, Dict, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# -----------------------------
# Robust extraction (x,y)
# -----------------------------
def _as_numpy(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "numpy") and callable(getattr(x, "numpy")):
        return x.numpy()
    return np.asarray(x)


def _extract_xy_from_element(elem: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if elem is None:
        return None

    if isinstance(elem, (tuple, list)):
        # (x,y) or ((x,...),y)
        if len(elem) >= 2:
            x, y = elem[0], elem[1]
            if isinstance(x, (tuple, list)) and len(x) >= 1:
                x = x[0]
            return _as_numpy(x), _as_numpy(y)

    if isinstance(elem, dict):
        x = elem.get("x", None) or elem.get("inputs", None) or elem.get("X", None)
        y = elem.get("y", None) or elem.get("targets", None) or elem.get("Y", None) or elem.get("label", None)
        if x is not None and y is not None:
            return _as_numpy(x), _as_numpy(y)

    return None


def _extract_xy_from_bundle(bundle: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if bundle is None:
        return None

    got = _extract_xy_from_element(bundle)
    if got is not None and got[0] is not None and got[1] is not None:
        return got

    if isinstance(bundle, dict):
        # common array bundle keys
        x = bundle.get("x_train", None) or bundle.get("train_x", None) or bundle.get("X_train", None)
        y = bundle.get("y_train", None) or bundle.get("train_y", None) or bundle.get("Y_train", None)
        if x is not None and y is not None:
            return _as_numpy(x), _as_numpy(y)

        # common dataset keys
        for k in ("train_ds", "dataset", "ds", "train_dataset"):
            ds = bundle.get(k, None)
            if ds is not None:
                got2 = _extract_xy_from_bundle(ds)
                if got2 is not None:
                    return got2

    # tf.data.Dataset-ish
    if hasattr(bundle, "__iter__"):
        try:
            it = iter(bundle)
            elem = next(it)
            got = _extract_xy_from_element(elem)
            if got is not None:
                return got
        except Exception:
            pass

    return None


# -----------------------------
# Bit conversion
# -----------------------------
def _to_bit_matrix(a: np.ndarray, bits: int) -> np.ndarray:
    """
    Convert array to 0/1 bit matrix.

    Supported:
      - float32 -> 32-bit IEEE (via view uint32)
      - uint32  -> 32-bit
      - float64 -> 64-bit (bits must be 64)
      - uint64  -> 64-bit

    Returns:
      if input is (..., T) or (..., T, 1): returns (..., T, bits)
      if input is (...,) scalar-like: returns (..., 1, bits)
    """
    if a is None:
        raise ValueError("Input array is None")

    a = np.asarray(a)

    # squeeze last singleton feature if present
    if a.ndim >= 1 and a.shape[-1] == 1:
        a = a[..., 0]

    # ensure at least (B,T)
    if a.ndim == 1:
        a = a[None, :]  # (1,T)
    elif a.ndim == 0:
        a = a.reshape(1, 1)

    # We want to treat last dimension as time T.
    # If a is (B,T,...) weird, keep only (B,T) by flattening remaining dims into features later.
    if a.ndim > 2:
        # If (B,T,F) choose F=0; if (B,T,...) choose first feature axis
        a = a[..., 0]
        if a.ndim > 2:
            a = a.reshape(a.shape[0], a.shape[1])

    if bits == 32:
        if a.dtype == np.float32:
            u = a.view(np.uint32)
        elif a.dtype == np.uint32:
            u = a
        else:
            # attempt safe cast if floats came in as float64 but represent float32 values
            if np.issubdtype(a.dtype, np.floating):
                u = a.astype(np.float32).view(np.uint32)
            else:
                u = a.astype(np.uint32)
        # unpack bits (big-endian within each word for consistent viewing)
        b = np.unpackbits(u.view(np.uint8), axis=-1)
        # u.view(uint8) gives 4 bytes per value -> 32 bits in byte order; unpackbits yields MSB-first per byte
        b = b.reshape(u.shape[0], u.shape[1], 32)
        return b.astype(np.uint8)

    if bits == 64:
        if a.dtype == np.float64:
            u = a.view(np.uint64)
        elif a.dtype == np.uint64:
            u = a
        else:
            if np.issubdtype(a.dtype, np.floating):
                u = a.astype(np.float64).view(np.uint64)
            else:
                u = a.astype(np.uint64)
        b = np.unpackbits(u.view(np.uint8), axis=-1).reshape(u.shape[0], u.shape[1], 64)
        return b.astype(np.uint8)

    raise ValueError(f"Unsupported bits={bits}. Use 32 or 64.")


def _hamming_rowwise(xb: np.ndarray, yb: np.ndarray) -> np.ndarray:
    """
    xb: (T,bits) yb: (T,bits) or (1,bits)
    returns hamming per row in xb (broadcast y as needed)
    """
    if yb.shape[0] == 1 and xb.shape[0] > 1:
        yb2 = np.repeat(yb, xb.shape[0], axis=0)
    else:
        T = min(xb.shape[0], yb.shape[0])
        xb = xb[:T]
        yb2 = yb[:T]
    return np.sum(xb ^ yb2, axis=1)


# -----------------------------
# Main
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Bit-matrix pairing audit (NO training)")
    ap.add_argument("--config", required=True, help="Path to base YAML config")
    ap.add_argument("--config_override", default=None, help="Optional JSON override path (if your ConfigManager supports it)")
    ap.add_argument("--run_name", default="bit_pairing_audit", help="Output folder name under results/")
    ap.add_argument("--out_png", default=None, help="Optional explicit output PNG path")

    ap.add_argument("--bits", type=int, default=32, help="Bit width (32 for float32/uint32, 64 for float64/uint64)")
    ap.add_argument("--sample_idx", type=int, default=0, help="Which sample in the batch to visualize")
    ap.add_argument("--max_time", type=int, default=256, help="Max window length T to render (crop for readability)")
    ap.add_argument("--word_lines", type=str, default="",
                    help="Comma-separated vertical bit boundaries (e.g. '11,22' for 3x11-bit groups)")

    return ap.parse_args()


def _resolve_out_dir(config: Dict[str, Any], run_name: str) -> str:
    # Mirror runner behavior enough to keep outputs organized
    try:
        from experiments.core.paths import PathManager
        pm = PathManager(config, run_name)
        out_dir = getattr(pm, "out_dir", None)
        if out_dir:
            return out_dir
    except Exception:
        pass
    return os.path.join(REPO_ROOT, "results", run_name)


def main():
    # Keep environment consistent with pipeline (GPU settings etc.)
    try:
        from experiments.core.environment import setup_environment
        setup_environment()
    except Exception:
        pass

    args = parse_args()

    from experiments.core.config_manager import ConfigManager
    from experiments.data.file_discovery import FileDiscovery

    cfg_mgr = ConfigManager(args.config)
    config = cfg_mgr.config
    config["run_name"] = args.run_name

    out_dir = _resolve_out_dir(config, args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    # Build FileDiscovery and try to pull one (x,y) batch
    # (NO training; this is just data access)
    try:
        from experiments.core.paths import PathManager
        pm = PathManager(config, args.run_name)
        noise_dir = getattr(pm, "noise_dir", config.get("noise_dir"))
        clean_dir = getattr(pm, "clean_dir", config.get("clean_dir"))
    except Exception:
        noise_dir = config.get("noise_dir")
        clean_dir = config.get("clean_dir")

    fd = FileDiscovery(noise_dir=noise_dir, clean_dir=clean_dir, config=config)

    bundle = None
    try:
        bundle = fd.get_train_data(balance_by_ber=bool((config.get("training", {}) or {}).get("balance_ber", True)))
    except Exception as e:
        print(f"[WARN] get_train_data() failed: {e}")

    if bundle is None:
        try:
            bundle = fd.get_init_data()
        except Exception as e:
            raise RuntimeError(f"Could not get data from FileDiscovery.get_init_data(): {e}")

    got = _extract_xy_from_bundle(bundle)
    if got is None:
        raise RuntimeError(
            "Could not extract (x,y) from the data bundle. "
            "If your pipeline hides (x,y) deeper, paste the printed bundle keys/types and I’ll adapt this."
        )

    x, y = got
    if x is None or y is None:
        raise RuntimeError(f"Extracted x/y but one is None: x={type(x)}, y={type(y)}")

    # Normalize shapes for viewing
    # Expect common forms:
    #   x: (B,T) or (B,T,1)
    #   y: (B,T) or (B,T,1)  OR  (B,) / (B,1) / (B,1,1)
    x = np.asarray(x)
    y = np.asarray(y)

    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        x = x[:, :, None]
    if x.ndim >= 3 and x.shape[-1] != 1:
        # If multiple features, pick feature 0 for audit
        x = x[..., 0:1]

    # For y, support scalar target or sequence target
    if y.ndim == 1:
        y = y[:, None]  # (B,1)
    if y.ndim == 2:
        # could be (B,T) or (B,1)
        y = y[:, :, None]
    if y.ndim >= 3 and y.shape[-1] != 1:
        y = y[..., 0:1]

    B = min(x.shape[0], y.shape[0])
    si = int(np.clip(args.sample_idx, 0, max(B - 1, 0)))

    x1 = x[si]  # (T,1)
    y1 = y[si]  # (Ty,1) where Ty may be 1 or T

    xb = _to_bit_matrix(x1, bits=args.bits)[0]  # (T,bits)
    yb = _to_bit_matrix(y1, bits=args.bits)[0]  # (Ty,bits)

    # crop time for readability
    T = min(xb.shape[0], args.max_time)
    xb = xb[:T]
    yb = yb[:min(yb.shape[0], args.max_time)]

    # Build comparable Y for XOR view:
    if yb.shape[0] == 1 and xb.shape[0] > 1:
        yb_vis = np.repeat(yb, xb.shape[0], axis=0)
    else:
        T2 = min(xb.shape[0], yb.shape[0])
        xb = xb[:T2]
        yb_vis = yb[:T2]

    x_xor_y = xb ^ yb_vis

    # Stats
    ham = _hamming_rowwise(xb, yb)
    print(f"[INFO] x sample shape={x1.shape}, y sample shape={y1.shape}")
    print(f"[INFO] bit view: X={xb.shape}  Y={yb.shape}  XOR={x_xor_y.shape}")
    print(f"[HAMMING] per-row: mean={ham.mean():.2f}  min={ham.min()}  max={ham.max()}")

    # Parse word boundary lines
    vlines = []
    if args.word_lines.strip():
        for tok in args.word_lines.split(","):
            tok = tok.strip()
            if tok:
                try:
                    vlines.append(int(tok))
                except Exception:
                    pass

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)

    def _imshow(ax, mat, title: str):
        ax.imshow(mat, aspect="auto", interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("bit index")
        ax.set_ylabel("t (within window)")
        for v in vlines:
            ax.axvline(v - 0.5, linewidth=1)  # boundary between bits

    _imshow(axes[0], xb, "X bits (input window)")
    if yb.shape[0] == 1:
        _imshow(axes[1], yb, "Y bits (target, single)")
    else:
        _imshow(axes[1], yb_vis, "Y bits (target, sequence)")
    _imshow(axes[2], x_xor_y, "XOR (X ^ Y)")

    plt.tight_layout()

    out_png = args.out_png or os.path.join(out_dir, "bit_pairing_audit.png")
    fig.savefig(out_png)
    plt.close(fig)

    print(f"[OK] Saved: {out_png}")


if __name__ == "__main__":
    main()
