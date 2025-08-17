# data_processing/loader.py
import gzip
import os
from typing import Tuple
import pandas as pd
import tensorflow as tf

from data_processing.preprocess import reformat_lat_only_bitmaps, create_rolling_tensor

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

    with gzip.open(noise_path, "rt") as fn:
        noisy_df = pd.read_csv(fn)
    with gzip.open(clean_path, "rt") as fc:
        clean_df = pd.read_csv(fc)

    X, y_bits_flat = reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field)

    y_bits_df = pd.DataFrame(y_bits_flat.numpy(), columns=[f"bit_{i}" for i in range(32)])
    Y = create_rolling_tensor(y_bits_df, receptive_field)
    return X, Y, y_bits_flat
