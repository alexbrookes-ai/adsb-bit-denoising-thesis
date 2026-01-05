# utils/attn_superwindow.py
import numpy as np


def _compute_new_T(window_len: int, num_windows: int, stride: int) -> int:
    return int(window_len + (num_windows - 1) * stride)


def _compute_centers(*, window_len: int, num_windows: int, stride: int, new_T: int) -> list[int]:
    # Centers align with each constituent base-window center inside the superwindow.
    base_center = window_len // 2
    centers = [j * stride + base_center for j in range(num_windows)]
    centers = [c for c in centers if 0 <= c < new_T]
    return centers or [new_T // 2]


def pack_superwindows_dataset(
    pair,
    *,
    window_len: int,
    num_windows: int = 4,
    stride: int | None = None,
    label_mode: str = "center",   # kept for API compatibility
    pad_mode: str = "edge",       # "edge" | "zero" | "drop"
    return_meta: bool = False,
):
    """
    Arrays in, arrays out.

    This packs *window sequences* into a longer superwindow, by placing k base windows
    at offsets j*stride.

    IMPORTANT NOTE:
      - This function assumes the first dimension is the "window index" (N windows),
        and each window has shape (T,F).
      - It does NOT create windows from raw trajectories; it only packs already-windowed tensors.

    Args:
      pair: (X, Y)
        X: (N, T, Fx) where T == window_len
        Y: (N, T, Fy) where T == window_len
      window_len: base window length (T)
      num_windows: k sub-windows per superwindow
      stride: offset between starts of adjacent sub-windows inside the superwindow.
              If None, defaults to window_len (butt-joined).
      label_mode: kept for compatibility (not used; you already handle centers elsewhere)
      pad_mode:
        - "drop": only produce fully valid superwindows (no padding); requires enough N.
        - "edge": if there are not enough windows to place all k windows at the end,
                  pad by repeating the nearest available window index.
        - "zero": same as "edge" for index selection, but fills missing placements with zeros.
      return_meta: if True, returns ((X_sw,Y_sw), new_T, meta_dict)

    Returns:
      (X_sw, Y_sw), new_T
      or if return_meta=True:
      (X_sw, Y_sw), new_T, meta

    Shapes:
      X_sw: (N_sw, new_T, Fx)
      Y_sw: (N_sw, new_T, Fy)
      new_T = window_len + (k-1)*stride

    meta:
      {
        "base_T": window_len,
        "k": num_windows,
        "stride": stride,
        "new_T": new_T,
        "centers": [...],
        "pad_mode": pad_mode,
      }
    """
    X, Y = pair
    X = np.asarray(X)
    Y = np.asarray(Y)

    if X.ndim != 3 or Y.ndim != 3:
        raise ValueError(f"Expected (N,T,F) arrays; got X.shape={X.shape}, Y.shape={Y.shape}")

    N, T, Fx = X.shape
    Ny, Ty, Fy = Y.shape
    if Ny != N:
        raise ValueError(f"X and Y must have same N; got X.N={N}, Y.N={Ny}")
    if T != window_len or Ty != window_len:
        raise ValueError(f"window_len={window_len} but X.T={T}, Y.T={Ty}")

    if stride is None:
        stride = window_len
    stride = int(stride)
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")
    if num_windows <= 0:
        raise ValueError(f"num_windows must be > 0, got {num_windows}")

    new_T = _compute_new_T(window_len, num_windows, stride)

    # We pack by selecting "start indices" s over the window index axis.
    # For each packed sample i, we read X[s + j*stride] for j=0..k-1 (with padding if enabled).
    if pad_mode not in ("drop", "edge", "zero"):
        raise ValueError(f"pad_mode must be one of ['drop','edge','zero']; got {pad_mode}")

    if pad_mode == "drop":
        max_start = N - 1 - (num_windows - 1) * stride
        if max_start < 0:
            empty_X = X[:0].reshape((0, new_T, Fx))
            empty_Y = Y[:0].reshape((0, new_T, Fy))
            meta = {
                "base_T": window_len, "k": num_windows, "stride": stride, "new_T": new_T,
                "centers": _compute_centers(window_len=window_len, num_windows=num_windows, stride=stride, new_T=new_T),
                "pad_mode": pad_mode,
            }
            return ((empty_X, empty_Y), new_T, meta) if return_meta else ((empty_X, empty_Y), new_T)

        starts = np.arange(0, max_start + 1, dtype=int)  # dense packing
    else:
        # Allow starts up to N-1; beyond-the-end indices will be handled via padding rules.
        starts = np.arange(0, N, dtype=int)

    N_sw = int(len(starts))
    X_sw = np.zeros((N_sw, new_T, Fx), dtype=X.dtype)
    Y_sw = np.zeros((N_sw, new_T, Fy), dtype=Y.dtype)

    # For "edge": we clamp missing source indices to [0, N-1].
    # For "zero": we leave missing placements as zeros (do not write for out-of-range src).
    clamp = (pad_mode == "edge")
    allow_zero = (pad_mode == "zero")

    for i, s in enumerate(starts):
        for j in range(int(num_windows)):
            src_idx = int(s + j * stride)
            dst_t0 = int(j * stride)

            if 0 <= src_idx < N:
                X_sw[i, dst_t0:dst_t0 + window_len, :] = X[src_idx]
                Y_sw[i, dst_t0:dst_t0 + window_len, :] = Y[src_idx]
            else:
                if clamp:
                    src_idx2 = 0 if src_idx < 0 else (N - 1)
                    X_sw[i, dst_t0:dst_t0 + window_len, :] = X[src_idx2]
                    Y_sw[i, dst_t0:dst_t0 + window_len, :] = Y[src_idx2]
                elif allow_zero:
                    # leave zeros
                    pass
                else:
                    # Should never happen (drop mode already prevented)
                    pass

    meta = {
        "base_T": int(window_len),
        "k": int(num_windows),
        "stride": int(stride),
        "new_T": int(new_T),
        "centers": _compute_centers(window_len=window_len, num_windows=num_windows, stride=stride, new_T=new_T),
        "pad_mode": str(pad_mode),
        "label_mode": str(label_mode),
    }
    return ((X_sw, Y_sw), new_T, meta) if return_meta else ((X_sw, Y_sw), new_T)
