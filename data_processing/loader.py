# data_processing/loader.py
import gzip
import os
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import tensorflow as tf

from data_processing.preprocess import (
    reformat_lat_only_bitmaps,
    create_rolling_tensor,
    get_first_3600_rows,
    dataframe_to_tensor,
    u32_to_bits,
)

# -----------------------------
# Readers
# -----------------------------

def _read_csv_gz(path: str) -> pd.DataFrame:
    with gzip.open(path, "rt") as f:
        df = pd.read_csv(f,  low_memory=False)
    return df

def _read_clean_csv_gz(clean_path: str) -> pd.DataFrame:
    df = _read_csv_gz(clean_path)
    if "lat" not in df.columns:
        raise ValueError(f"[loader] clean file missing 'lat': {clean_path}")
    return df

def _read_noisy_csv_gz(noise_path: str) -> pd.DataFrame:
    df = _read_csv_gz(noise_path)
    if "lat" not in df.columns:
        raise ValueError(f"[loader] noisy file missing 'lat': {noise_path}")
    return df

def _read_npz_u32_pair(noise_npz_path: str, max_rows: int = 3600) -> tuple[np.ndarray, np.ndarray]:
    """
    NPZ must contain:
      - lat_u32
      - clean_lat_u32
    """
    with np.load(noise_npz_path) as data:
        if "lat_u32" not in data.files:
            raise ValueError(f"[loader] npz missing 'lat_u32': {noise_npz_path} (has {data.files})")
        if "clean_lat_u32" not in data.files:
            raise ValueError(f"[loader] npz missing 'clean_lat_u32': {noise_npz_path} (has {data.files})")

        noisy = np.asarray(data["lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]
        clean = np.asarray(data["clean_lat_u32"], dtype=np.uint32).reshape(-1)[:max_rows]

    return noisy, clean

# -----------------------------
# Bit-exact NPZ path
# -----------------------------

def _reformat_lat_only_bitmaps_from_u32_pair(
    noisy_lat_u32: np.ndarray,
    clean_lat_u32: np.ndarray,
    receptive_field: int,
    index: Optional[pd.Index] = None,
) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Bit-exact path:
      noisy_lat_u32 -> bits -> rolling windows X: (N, rf, 32)
      clean_lat_u32 -> bits -> y_bits_flat: (N, 32)
    """
    noisy_lat_u32 = np.asarray(noisy_lat_u32, dtype=np.uint32).reshape(-1)
    clean_lat_u32 = np.asarray(clean_lat_u32, dtype=np.uint32).reshape(-1)

    N = min(int(noisy_lat_u32.shape[0]), int(clean_lat_u32.shape[0]))
    if N <= 0:
        raise ValueError("[loader] No samples after NPZ alignment/capping")

    noisy_bits = u32_to_bits(noisy_lat_u32[:N], index=index)
    clean_bits = u32_to_bits(clean_lat_u32[:N], index=index)

    X = create_rolling_tensor(noisy_bits, int(receptive_field))  # (N, rf, 32)
    y_bits_flat = dataframe_to_tensor(clean_bits)                # (N, 32)
    return X, y_bits_flat

# -----------------------------
# Public API
# -----------------------------

def load_one_pair_by_paths(
    noise_path: str,
    clean_path: str,
    receptive_field: int,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Produce:
      X:  (N, rf, 32) noisy windows
      Y:  (N, rf, 32) clean windows
      y_bits_flat: (N, 32) clean bits per timestep

    Supports:
      - Legacy: noise .csv.gz + clean .csv.gz
      - New:    noise .npz (lat_u32 + clean_lat_u32) + optional clean .csv.gz (for index alignment)
    """
    if not os.path.isfile(noise_path):
        raise FileNotFoundError(noise_path)

    rf = int(receptive_field)

    # -------------------------
    # NPZ bit-exact path
    # -------------------------
    if noise_path.endswith(".npz"):
        noisy_u32, clean_u32 = _read_npz_u32_pair(noise_path, max_rows=3600)

        # Optional: use clean CSV index (and length cap) for stable alignment
        idx = None
        if clean_path and os.path.isfile(clean_path):
            try:
                clean_df = _read_clean_csv_gz(clean_path)
                clean_lat = get_first_3600_rows(clean_df[["lat"]])
                idx = clean_lat.index
                N_csv = int(len(clean_lat))
                if N_csv > 0:
                    noisy_u32 = noisy_u32[:N_csv]
                    clean_u32 = clean_u32[:N_csv]
            except Exception:
                idx = None

        X, y_bits_flat = _reformat_lat_only_bitmaps_from_u32_pair(
            noisy_lat_u32=noisy_u32,
            clean_lat_u32=clean_u32,
            receptive_field=rf,
            index=idx,
        )

    # -------------------------
    # Legacy float->bits path
    # -------------------------
    else:
        if not os.path.isfile(clean_path):
            raise FileNotFoundError(clean_path)

        noisy_df = _read_noisy_csv_gz(noise_path)
        clean_df = _read_clean_csv_gz(clean_path)

        X, y_bits_flat = reformat_lat_only_bitmaps(noisy_df, clean_df, rf)

    # Build rolling clean windows Y from y_bits_flat
    y_bits_df = pd.DataFrame(y_bits_flat.numpy(), columns=[f"bit_{i}" for i in range(32)])
    Y = create_rolling_tensor(y_bits_df, rf)

    return X, Y, y_bits_flat
