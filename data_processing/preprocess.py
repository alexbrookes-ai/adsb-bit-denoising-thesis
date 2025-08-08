import numpy as np
import pandas as pd
import tensorflow as tf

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
    """
    pad_width = (n - 1) // 2
    padded = np.pad(df.values, ((pad_width, pad_width), (0, 0)), mode='constant')
    windows = [padded[i:i + n] for i in range(len(df))]
    return tf.convert_to_tensor(np.array(windows, dtype=np.float32), dtype=tf.float32)

def dataframe_to_tensor(df: pd.DataFrame) -> tf.Tensor:
    return tf.convert_to_tensor(df.values, dtype=tf.float32)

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

