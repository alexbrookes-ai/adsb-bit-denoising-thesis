#!/usr/bin/env python3
"""
experiments/test_window_center.py
----------------------------------------------------------------------
SELF-CONTAINED WINDOW CENTER TEST (NO YAML, NO MODEL, NO TRAINING)

Goal:
- Load ONE trajectory (prefer NPZ bit-exact: lat_u32)
- Convert to bits (T,32) with SAME convention as preprocess.u32_to_bits:
    bit_0 is MSB/sign (MSB-first)
- Build rolling windows using preprocess.create_rolling_tensor:
    windows: (T, W, 32), zero padded
- Verify: windows[t, center_index, :] == original_bits[t, :], for all t
"""

from __future__ import annotations

import argparse
import gzip
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Ensure repo root is on sys.path (same pattern as exp_runner.py)
# ---------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Import the EXACT preprocessing utilities used in training
from data_processing.preprocess import create_rolling_tensor, u32_to_bits, float_to_bits, get_first_3600_rows


def _pick_one_file(noise_dir: str, ber: Optional[int], prefer_npz: bool = True) -> str:
    if not noise_dir or not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"--noise_dir not found: {noise_dir}")

    cands = []
    for root, _, files in os.walk(noise_dir):
        for fn in files:
            if not (fn.endswith(".npz") or fn.endswith(".csv.gz") or fn.endswith(".csv")):
                continue
            if ber is not None and f"BER{int(ber)}" not in fn:
                continue
            cands.append(os.path.join(root, fn))

    if not cands:
        raise FileNotFoundError(f"No trajectory files found in {noise_dir} (ber={ber})")

    if prefer_npz:
        npz = [p for p in cands if p.endswith(".npz")]
        if npz:
            cands = npz

    cands.sort()
    return cands[0]


def _load_noisy_bits_Tx32(noise_path: str, max_rows: int = 3600) -> np.ndarray:
    """
    Returns (T,32) uint8 bits, MSB-first (bit_0 is MSB/sign).
    """
    if noise_path.endswith(".npz"):
        with np.load(noise_path) as data:
            if "lat_u32" not in data.files:
                raise ValueError(f"[TEST] NPZ missing lat_u32: {noise_path} (has {data.files})")
            u32 = np.asarray(data["lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]
        bits_df = u32_to_bits(u32)  # MSB-first, columns bit_0..bit_31
        return bits_df.to_numpy(dtype=np.uint8, copy=False)

    # CSV path: float->bits
    if noise_path.endswith(".csv.gz"):
        with gzip.open(noise_path, "rt") as f:
            df = pd.read_csv(f, low_memory=False)
    else:
        df = pd.read_csv(noise_path, low_memory=False)

    if "lat" not in df.columns:
        raise ValueError(f"[TEST] CSV missing 'lat' column: {noise_path}")

    lat = get_first_3600_rows(df[["lat"]])
    bits_df = float_to_bits(lat)  # MSB-first, columns bit_0..bit_31
    return bits_df.to_numpy(dtype=np.uint8, copy=False)


def _infer_center_index(W: int) -> int:
    # Must match create_rolling_tensor padding:
    # left = W//2, right = W-1-left => center index is left
    return int(W // 2)


def _run_center_test(noisy_bits: np.ndarray, W: int) -> None:
    if noisy_bits.ndim != 2 or noisy_bits.shape[1] != 32:
        raise ValueError(f"[TEST] Expected noisy_bits (T,32), got {noisy_bits.shape}")

    T = int(noisy_bits.shape[0])
    if T <= 0:
        raise ValueError("[TEST] Empty trajectory")

    # Use SAME function as training
    df_bits = pd.DataFrame(noisy_bits, columns=[f"bit_{i}" for i in range(32)])
    windows_tf = create_rolling_tensor(df_bits, int(W))  # (T, W, 32) float32
    windows = windows_tf.numpy()

    C = _infer_center_index(W)

    center = windows[:, C, :]                  # (T,32) float32
    center_u8 = (center > 0.5).astype(np.uint8)
    orig_u8 = noisy_bits.astype(np.uint8, copy=False)

    mism = np.where(center_u8 != orig_u8)
    if mism[0].size == 0:
        print(f"[TEST] PASS ✅  window center matches original noisy bits for all timesteps.")
        print(f"[TEST] Details: T={T}  W={W}  center_index={C}  windows.shape={windows.shape}")
        return

    t0 = int(mism[0][0])
    b0 = int(mism[1][0])
    print(f"[TEST] FAIL ❌  first mismatch at t={t0}, bit={b0}")
    print(f"[TEST]   orig={int(orig_u8[t0,b0])}  center={int(center_u8[t0,b0])}")

    lo = max(0, t0 - 2)
    hi = min(T, t0 + 3)
    print(f"[TEST]   Showing orig bits for t in [{lo},{hi}):")
    for t in range(lo, hi):
        s = "".join(str(int(x)) for x in orig_u8[t])
        print(f"    t={t:4d}: {s}")
    print(f"[TEST]   Showing center bits for t in [{lo},{hi}):")
    for t in range(lo, hi):
        s = "".join(str(int(x)) for x in center_u8[t])
        print(f"    t={t:4d}: {s}")

    raise SystemExit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise_file", default=None, help="Path to ONE noisy traj (.npz preferred, else .csv.gz/.csv)")
    ap.add_argument("--noise_dir", default=None, help="Directory to search for a traj if --noise_file not given")
    ap.add_argument("--ber", type=int, default=None, help="Filter by BERxx in filename when picking from dir")
    ap.add_argument("--W", type=int, default=33, help="Window length / receptive_field")
    ap.add_argument("--max_rows", type=int, default=3600, help="Cap timesteps read from file")
    args = ap.parse_args()

    if args.noise_file:
        noise_path = args.noise_file
    else:
        if not args.noise_dir:
            raise SystemExit("Provide either --noise_file or --noise_dir")
        noise_path = _pick_one_file(args.noise_dir, args.ber, prefer_npz=True)

    noise_path = os.path.abspath(noise_path)
    print(f"[TEST] Using noisy trajectory: {noise_path}")

    noisy_bits = _load_noisy_bits_Tx32(noise_path, max_rows=int(args.max_rows))
    _run_center_test(noisy_bits, int(args.W))


if __name__ == "__main__":
    main()
