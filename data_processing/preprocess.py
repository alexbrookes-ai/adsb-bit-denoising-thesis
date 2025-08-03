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
    if df.shape[1] != 1:
        raise ValueError("Input DataFrame must have exactly one column")

    bit_df = pd.DataFrame(index=df.index, columns=[f'bit_{i}' for i in range(32)])

    for index, value in df.iloc[:, 0].items():
        try:
            int_value = np.float32(value).view(np.int32)
            bit_string = format(int_value & 0xFFFFFFFF, '032b')
            if '-' in bit_string:
                raise ValueError(f"Unexpected '-' in binary string for value {value}")
            bit_df.iloc[index, :] = list(bit_string)
        except Exception as e:
            raise ValueError(f"Exception at index {index} for value {value}: {e}")

    return bit_df.astype(int)

def create_rolling_tensor(df: pd.DataFrame, n: int) -> tf.Tensor:
    pad_width = (n - 1) // 2
    padded = pd.DataFrame(np.pad(df.values, ((pad_width, pad_width), (0, 0)), mode='constant'))
    windows = [padded.iloc[i:i + n].values for i in range(len(df))]
    return tf.convert_to_tensor(np.array(windows), dtype=tf.float32)

def dataframe_to_tensor(df: pd.DataFrame) -> tf.Tensor:
    return tf.convert_to_tensor(df.values, dtype=tf.float32)

def reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field):
    noisy_bits = float_to_bits(get_first_3600_rows(noisy_df[['lat']]))
    clean_bits = float_to_bits(get_first_3600_rows(clean_df[['lat']]))

    noisy_tensor = create_rolling_tensor(noisy_bits, receptive_field)
    clean_tensor = dataframe_to_tensor(clean_bits)

    return noisy_tensor, clean_tensor
