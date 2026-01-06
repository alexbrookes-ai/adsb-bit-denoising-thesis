# data_processing/bit_utils.py
import struct
import numpy as np
import pandas as pd
import tensorflow as tf

# ========== FLOAT <--> BIT CONVERSIONS ==========

def float_to_bitstring(value: float) -> str:
    """Converts a float32 to a 32-character binary string."""
    int_value = np.float32(value).view(np.uint32)
    return format(int(int_value), '032b')

def bitstring_to_float(bits: str) -> float:
    """Converts a 32-character bit string back to a float."""
    return struct.unpack('>f', int(bits, 2).to_bytes(4, byteorder='big'))[0]

# ========== DATAFRAME/TENSOR UTILS ==========

def float_df_to_bit_df(df: pd.DataFrame) -> pd.DataFrame:
    """Converts a 1-column DataFrame of float32 to a 32-column bit DataFrame."""
    if df.shape[1] != 1:
        raise ValueError("Expected 1-column DataFrame")

    bit_df = pd.DataFrame(index=df.index, columns=[f'bit_{i}' for i in range(32)])
    for idx, val in df.iloc[:, 0].items():
        bit_str = float_to_bitstring(val)
        bit_df.iloc[idx] = list(bit_str)

    return bit_df.astype(int)

def bit_df_to_float_df(bit_df: pd.DataFrame) -> pd.DataFrame:
    """Converts a 32-column bit DataFrame back to 1-column float32 DataFrame."""
    if bit_df.shape[1] != 32:
        raise ValueError("Expected 32-bit wide input")

    bitstrings = bit_df.astype(str).agg(''.join, axis=1)
    floats = bitstrings.apply(bitstring_to_float)
    return pd.DataFrame(floats, columns=["float_value"])

# ========== TENSOR UTILS ==========

def tensor_to_float(tensor: tf.Tensor) -> tf.Tensor:
    """Rounds tensor bits and converts back to float tensor."""
    tensor = tf.where(tf.cast(tensor, tf.float32) > 0.5, 1, 0)
    df = pd.DataFrame(tensor.numpy(), columns=[f'bit_{i}' for i in range(32)])
    df['bitstream'] = df.astype(str).agg(''.join, axis=1)
    float_values = df['bitstream'].apply(bitstring_to_float)
    return tf.convert_to_tensor(float_values.values, dtype=tf.float32)

# ========== BITWORD SPLITTING FOR GRAPH INPUT ==========

def split_32bit_to_3x11(bitstring: str) -> list[str]:
    """Splits a 32-bit binary string into three 11-bit chunks, discarding the last bit."""
    return [bitstring[i:i+11] for i in range(0, 33, 11)]

def float_to_3bitwords(value: float) -> list[str]:
    """Converts float to 3×11-bit strings (for graph construction)."""
    bits = float_to_bitstring(value)
    return split_32bit_to_3x11(bits)
