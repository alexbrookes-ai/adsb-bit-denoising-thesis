# data_processing/preprocess.py
import numpy as np
import pandas as pd
import tensorflow as tf

def u32_to_bits(u32: np.ndarray, index=None) -> pd.DataFrame:
    """
    Convert a uint32 array of IEEE-754 float32 bit patterns into an (N,32) bit DataFrame.
    MSB-first (bit_0 is sign), values in {0,1}. Bit-exact (no float parsing).
    """
    u32 = np.asarray(u32)
    if u32.dtype != np.uint32:
        u32 = u32.astype(np.uint32, copy=False)

    N = int(u32.shape[0])
    shifts = np.arange(31, -1, -1, dtype=np.uint32)  # MSB->LSB
    bits = ((u32[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)  # (N,32)

    bit_cols = [f"bit_{i}" for i in range(32)]
    return pd.DataFrame(bits, index=index if index is not None else None, columns=bit_cols)


def clip_lat_lon(df):
    df = df.copy()
    df['lat'] = df['lat'].clip(lower=-90, upper=90)
    df['lon'] = df['lon'].clip(lower=-180, upper=180)
    return df

def get_first_3600_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.iloc[:3600] if len(df) > 3600 else df.copy()

def float_to_bits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a 1-col DataFrame of floats to IEEE-754 float32 bitmaps (N,32),
    MSB-first (bit_0 is the sign bit), with values in {0,1}.
    Vectorized, preserves every bit pattern (NaN/Inf included).
    """
    if df.shape[1] != 1:
        raise ValueError("Input DataFrame must have exactly one column")

    # Ensure float32, then view-cast to uint32 to avoid signed-mask overflow
    arr = np.asarray(df.iloc[:, 0].values, dtype=np.float32)
    u32 = arr.view(np.uint32)

    # Unpack bits MSB->LSB to match Python's '032b' string behavior
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    bits = ((u32[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)  # (N,32)

    bit_cols = [f'bit_{i}' for i in range(32)]  # bit_0 is MSB/sign, same as before
    return pd.DataFrame(bits, index=df.index, columns=bit_cols)

def create_rolling_tensor(df: pd.DataFrame, n: int) -> tf.Tensor:
    """
    Create zero-padded rolling windows of length n from a (N,D) DataFrame.
    Returns shape (N, n, D) as float32.

    Handles even/odd n by padding asymmetrically:
      left = n//2, right = n-1-left
    """
    X = df.to_numpy(dtype=np.float32, copy=False)  # (N, D)
    N, D = X.shape
    n = int(n)
    if N == 0 or n <= 0:
        raise ValueError(f"[create_rolling_tensor] Invalid shapes: N={N}, n={n}")

    left = n // 2
    right = n - 1 - left  # ensures full-length windows for even n

    Xpad = np.pad(X, ((left, right), (0, 0)), mode='constant', constant_values=0.0)  # (N+left+right, D)

    # Vectorized gather of all windows
    idx = np.arange(N)[:, None] + np.arange(n)[None, :]  # (N, n)
    windows = Xpad[idx]  # (N, n, D)

    return tf.convert_to_tensor(windows, dtype=tf.float32)

def dataframe_to_tensor(df: pd.DataFrame) -> tf.Tensor:
    return tf.convert_to_tensor(df.to_numpy(dtype=np.float32, copy=False), dtype=tf.float32)

def reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field):
    """
    Take raw float latitudes from noisy/clean dataframes,
    convert to 32-bit representations, then package:
      X: (N, rf, 32) rolling windows of noisy bits
      y_bits_flat: (N, 32) clean bits (center-frame supervision)
    """
    # IMPORTANT: no clipping/sanitizing — we keep *all* bit patterns
    noisy_bits = float_to_bits(get_first_3600_rows(noisy_df[['lat']]))
    clean_bits = float_to_bits(get_first_3600_rows(clean_df[['lat']]))

    noisy_tensor = create_rolling_tensor(noisy_bits, receptive_field)   # (N, rf, 32)
    clean_tensor = dataframe_to_tensor(clean_bits)                      # (N, 32)

    return noisy_tensor, clean_tensor


