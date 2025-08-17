# evaluation/metrics.py
import numpy as np
import tensorflow as tf
from data_processing.bit_utils import tensor_to_float


def bits_to_float_numpy(bits: np.ndarray) -> np.ndarray:
    """
    Convert (N, 32) bit arrays -> float using the repo's canonical decoder.
    Safe to call in eager mode (outside Keras graphs).
    """
    t = tf.convert_to_tensor(bits, dtype=tf.float32)
    t = tf.reshape(t, [-1, 32])  # handle (32,) or (N,32)
    return tensor_to_float(t).numpy()


def _sanitize(a: np.ndarray) -> np.ndarray:
    """Drop non-finite values to keep RMSE stable."""
    a = np.asarray(a, dtype=np.float64)
    mask = np.isfinite(a)
    if not np.all(mask):
        a = a[mask]
    return a


def rmse_from_float(a: np.ndarray, b: np.ndarray, clip_range=None) -> float:
    """
    RMSE between float arrays. Optional clipping (e.g., [-90, 90]).
    """
    a = _sanitize(a)
    b = _sanitize(b)
    if a.size == 0 or b.size == 0:
        raise ValueError("Empty inputs after sanitization.")

    if clip_range is not None:
        lo, hi = float(clip_range[0]), float(clip_range[1])
        a = np.clip(a, lo, hi)
        b = np.clip(b, lo, hi)

    diff = a - b
    return float(np.sqrt(np.mean(diff * diff)))


def rmse_from_flat(pred_bits: np.ndarray, true_bits: np.ndarray, clip_range=None) -> float:
    """
    Convenience: RMSE after decoding bit-vectors to floats.
    """
    pred_f = bits_to_float_numpy(pred_bits)
    true_f = bits_to_float_numpy(true_bits)
    return rmse_from_float(true_f, pred_f, clip_range=clip_range)
