# data_processing/loader.py
import gzip
import os
from typing import Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from data_processing.preprocess import (
    reformat_lat_only_bitmaps,
    create_rolling_tensor,
    float_to_bits,
    get_first_3600_rows,
    dataframe_to_tensor,
    u32_to_bits,
)

def _read_clean_csv_gz(clean_path: str) -> pd.DataFrame:
    with gzip.open(clean_path, "rt") as fc:
        df = pd.read_csv(fc)
    if "lat" not in df.columns:
        raise ValueError(f"[load_one_pair_by_paths] clean file missing 'lat': {clean_path}")
    return df

def _read_noisy_csv_gz(noise_path: str) -> pd.DataFrame:
    with gzip.open(noise_path, "rt") as fn:
        df = pd.read_csv(fn)
    if "lat" not in df.columns:
        raise ValueError(f"[load_one_pair_by_paths] noisy file missing 'lat': {noise_path}")
    return df

def _read_noisy_npz_u32(noise_path: str) -> np.ndarray:
    data = np.load(noise_path)
    if "lat_u32" not in data.files:
        raise ValueError(f"[load_one_pair_by_paths] npz missing 'lat_u32': {noise_path} (has {data.files})")
    lat_u32 = data["lat_u32"]
    if lat_u32.dtype != np.uint32:
        lat_u32 = lat_u32.astype(np.uint32, copy=False)
    return lat_u32

def _reformat_lat_only_bitmaps_from_u32(noisy_lat_u32: np.ndarray, clean_df: pd.DataFrame, receptive_field: int):
    """
    Bit-exact path:
      noisy_lat_u32 -> (N,32) noisy bits -> rolling windows (N, rf, 32)
      clean_df['lat'] -> (N,32) clean bits -> y_bits_flat (N,32)
    """
    clean_lat = get_first_3600_rows(clean_df[["lat"]])

    # Cap to 3600 and align lengths deterministically
    noisy_lat_u32 = np.asarray(noisy_lat_u32, dtype=np.uint32)
    if noisy_lat_u32.ndim != 1:
        noisy_lat_u32 = noisy_lat_u32.reshape(-1)
    noisy_lat_u32 = noisy_lat_u32[:3600]

    N = min(len(clean_lat), int(noisy_lat_u32.shape[0]))
    if N <= 0:
        raise ValueError("[load_one_pair_by_paths] No samples after alignment/capping")

    clean_lat = clean_lat.iloc[:N]
    noisy_lat_u32 = noisy_lat_u32[:N]

    noisy_bits = u32_to_bits(noisy_lat_u32, index=clean_lat.index)
    clean_bits = float_to_bits(clean_lat)

    X = create_rolling_tensor(noisy_bits, receptive_field)          # (N, rf, 32)
    y_bits_flat = dataframe_to_tensor(clean_bits)                   # (N, 32)
    return X, y_bits_flat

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
    """
    if not os.path.isfile(noise_path):
        raise FileNotFoundError(noise_path)
    if not os.path.isfile(clean_path):
        raise FileNotFoundError(clean_path)

    clean_df = _read_clean_csv_gz(clean_path)

    # Noisy path can be legacy CSV.gz or bit-exact NPZ
    if noise_path.endswith(".npz"):
        noisy_lat_u32 = _read_noisy_npz_u32(noise_path)
        X, y_bits_flat = _reformat_lat_only_bitmaps_from_u32(noisy_lat_u32, clean_df, receptive_field)
    else:
        noisy_df = _read_noisy_csv_gz(noise_path)
        X, y_bits_flat = reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field)

    # Build rolling clean windows Y from y_bits_flat
    y_bits_df = pd.DataFrame(y_bits_flat.numpy(), columns=[f"bit_{i}" for i in range(32)])
    Y = create_rolling_tensor(y_bits_df, receptive_field)

    return X, Y, y_bits_flat
