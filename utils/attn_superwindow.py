# utils/attn_superwindow.py
import numpy as np

def pack_superwindows_dataset(
    pair,
    *,
    window_len: int,
    num_windows: int = 4,
    stride: int | None = None,
    label_mode: str = "center",  # kept for API compatibility
    pad_mode: str = "drop",      # kept for API compatibility
):
    """
    Arrays in, arrays out.

    Args:
      pair: (X, Y) each shaped (N, T, F) where T == window_len
      window_len: base window length (T)
      num_windows: k sub-windows per superwindow
      stride: offset between starts of adjacent sub-windows inside the superwindow.
              If None, defaults to window_len (i.e., butt-joined).

    Returns:
      (X_sw, Y_sw), new_T
        X_sw, Y_sw: (N_sw, new_T, F)
        new_T = window_len + (k-1)*stride
    """
    X, Y = pair

    # Ensure NumPy arrays (handles tf.Tensor, EagerTensors, etc.)
    X = np.asarray(X)
    Y = np.asarray(Y)

    if X.ndim != 3 or Y.ndim != 3:
        raise ValueError(f"Expected (N,T,F) arrays; got X.shape={X.shape}, Y.shape={Y.shape}")

    N, T, F = X.shape
    if T != window_len:
        raise ValueError(f"window_len={window_len} but X.shape[1]={T}")

    if stride is None:
        stride = window_len

    new_T = window_len + (num_windows - 1) * stride

    # Number of valid starting indices in original (N) to place k strided windows
    max_start = N - 1 - (num_windows - 1) * stride
    if max_start < 0:
        return (X[:0], Y[:0]), new_T

    starts = np.arange(0, max_start + 1, dtype=int)
    N_sw = len(starts)

    X_sw = np.zeros((N_sw, new_T, F), dtype=X.dtype)
    Y_sw = np.zeros((N_sw, new_T, F), dtype=Y.dtype)

    # Place each base window at offset j*stride; overlapping regions are overwritten
    for i, s in enumerate(starts):
        for j in range(num_windows):
            src_idx = s + j * stride
            dst_t0  = j * stride
            X_sw[i, dst_t0:dst_t0 + T, :] = X[src_idx]
            Y_sw[i, dst_t0:dst_t0 + T, :] = Y[src_idx]

    return (X_sw, Y_sw), new_T


