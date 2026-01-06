# data_processing/bit_utils.py
import numpy as np
import pandas as pd
import tensorflow as tf

# ============================================================
# FLOAT32 <--> UINT32 / BITSTRING (endian-safe)
# ============================================================

def float_to_uint32(value: float) -> np.uint32:
    """Bitcast float32 -> uint32 (bit-exact)."""
    x = np.asarray([value], dtype=np.float32)
    return x.view(np.uint32)[0]

def uint32_to_float(u: np.uint32) -> np.float32:
    """Bitcast uint32 -> float32 (bit-exact)."""
    x = np.asarray([u], dtype=np.uint32)
    return x.view(np.float32)[0]

def float_to_bitstring(value: float) -> str:
    """Converts a float32 to a 32-character binary string (MSB first)."""
    u = int(float_to_uint32(value))
    return format(u, "032b")

def bitstring_to_uint32(bits: str) -> np.uint32:
    """32-char '0/1' string -> uint32."""
    if len(bits) != 32 or any(c not in "01" for c in bits):
        raise ValueError(f"Expected 32-bit string of 0/1; got '{bits}'")
    return np.uint32(int(bits, 2))

def bitstring_to_float(bits: str) -> float:
    """Converts a 32-character bit string back to a float32 (bit-exact)."""
    return float(uint32_to_float(bitstring_to_uint32(bits)))

# ============================================================
# DATAFRAME UTILS (vectorized + correct indexing)
# ============================================================

def float_df_to_bit_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts a 1-column DataFrame of float32 to a 32-column bit DataFrame (MSB first).
    Output columns: bit_0 .. bit_31 where bit_0 is MSB.
    """
    if df.shape[1] != 1:
        raise ValueError("Expected 1-column DataFrame")

    vals = df.iloc[:, 0].to_numpy(dtype=np.float32, copy=False)
    u = vals.view(np.uint32)

    # Extract bits MSB->LSB
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    bits = ((u[:, None] >> shifts[None, :]) & 1).astype(np.uint8)

    bit_df = pd.DataFrame(bits, index=df.index, columns=[f"bit_{i}" for i in range(32)])
    return bit_df.astype(int)

def bit_df_to_float_df(bit_df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts a 32-column bit DataFrame (bit_0..bit_31, MSB first) back to float32.
    """
    if bit_df.shape[1] != 32:
        raise ValueError("Expected 32-bit wide input")

    b = bit_df.to_numpy(dtype=np.uint32, copy=False)
    b = (b > 0).astype(np.uint32)

    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    u = (b << shifts[None, :]).sum(axis=1).astype(np.uint32)

    f = u.view(np.float32)
    return pd.DataFrame(f.astype(np.float32), index=bit_df.index, columns=["float_value"])

# ============================================================
# TENSOR UTILS (fast, graph-friendly, bit-exact)
# ============================================================

def tensor_to_float(tensor: tf.Tensor) -> tf.Tensor:
    """
    Converts a (N,32) tensor of bit probabilities or bits to float32.
    Assumes columns are bit_0..bit_31 with bit_0 as MSB.
    - rounds >0.5 to 1 else 0
    - packs into uint32
    - bitcasts to float32
    Returns shape (N,) float32 tensor.
    """
    t = tf.convert_to_tensor(tensor)
    t = tf.cast(t > 0.5, tf.uint32)  # (N,32)

    # MSB->LSB shifts: 31..0
    shifts = tf.cast(tf.range(31, -1, -1), tf.uint32)  # (32,)
    u = tf.reduce_sum(tf.bitwise.left_shift(t, shifts[tf.newaxis, :]), axis=1)  # (N,)
    f = tf.bitcast(u, tf.float32)
    return f

# ============================================================
# BITWORD SPLITTING FOR GRAPH INPUT
# ============================================================

def split_32bit_to_3x11(bitstring: str) -> list[str]:
    """
    Convert 32 bits -> three 11-bit "words" by padding ONE trailing 0 bit to make 33.
    Returns exactly 3 strings, each length 11.
    """
    if len(bitstring) != 32 or any(c not in "01" for c in bitstring):
        raise ValueError(f"Expected 32-bit string of 0/1; got '{bitstring}'")
    bits33 = bitstring + "0"  # pad to 33 bits
    return [bits33[0:11], bits33[11:22], bits33[22:33]]

def float_to_3bitwords(value: float) -> list[str]:
    """Converts float32 to 3×11-bit word strings (with 1-bit pad to 33)."""
    bits = float_to_bitstring(value)
    return split_32bit_to_3x11(bits)
