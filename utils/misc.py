# utils/misc.py
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def to_numpy(x):
    """
    Convert tensors/arrays to a NumPy array without unnecessary copies.
    Works for:
      • tf.Tensor (eager): uses .numpy()
      • np.ndarray: returns as-is
      • array-like: np.asarray(...)
    """
    if isinstance(x, tf.Tensor):
        # In eager mode this is fine; we never call this inside a @tf.function
        return x.numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def save_plot(path: str) -> None:
    """Save current Matplotlib figure to path and close all to free memory."""
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
