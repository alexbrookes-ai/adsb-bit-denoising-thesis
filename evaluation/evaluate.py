# evaluation/evaluate.py
import gc
import numpy as np
import tensorflow as tf

from utils.misc import to_numpy
from utils.config_io import variant_name
from data_processing.loader import load_one_pair_by_paths
from data_processing.packing import maybe_pack_superwindows, center_indices_for_eval
from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency
from data_processing.bit_utils import tensor_to_float


def _bits_to_float_numpy(bits_np: np.ndarray) -> np.ndarray:
    """Convert (N, 32) bit arrays -> float via the canonical decoder."""
    t = tf.convert_to_tensor(bits_np, dtype=tf.float32)
    return tensor_to_float(t).numpy()


def _make_feed(encoder_model: tf.keras.Model, X, A=None):
    """
    Build a feed object matching the encoder's declared input names/order.
    Supports:
      - single input ('x_in' or 'inp_bits')
      - dual inputs ('x_in'/'inp_bits' + 'adj_in'/'inp_adj')
    """
    tensors = encoder_model.inputs
    if not isinstance(tensors, (list, tuple)):
        tensors = [tensors]
    names = [t.name.split(":")[0].split("/")[-1] for t in tensors]

    bag = {"x_in": X, "inp_bits": X, "adj_in": A, "inp_adj": A}

    if len(names) == 1:
        key = names[0]
        feed = bag.get(key, None)
        if feed is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        return feed

    feed_list = []
    for key in names:
        v = bag.get(key, None)
        if v is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        feed_list.append(v)
    return feed_list


def evaluate_over_pairs(
    vae,
    file_pairs,
    config,
    use_gnn: bool,
    model_rf: int,
    V: int | None = None,
    batch_size: int = 16,
    adj_tf_dtype: tf.dtypes.DType | None = None,
) -> float:
    """
    Evaluate float RMSE across a list of (noise_path, clean_path) pairs.

    - Respects superwindow packing (uses center indices).
    - Automatically matches the encoder's input signature (names/order).
    - Clips to config['rmse_clip_range'] if provided (default [-90, 90]).
    """
    centers = center_indices_for_eval(config, model_rf)
    var = variant_name(config["model_type"])
    base_rf = int(config.get("receptive_field_base", config.get("receptive_field", model_rf)))
    clip_range = config.get("rmse_clip_range", [-90.0, 90.0])

    if adj_tf_dtype is None:
        adj_tf_dtype = tf.float16 if use_gnn else tf.float32

    sse = 0.0
    n_total = 0

    for (noise_path, clean_path) in file_pairs:
        # Load and (maybe) pack into superwindows
        X, Y, _ = load_one_pair_by_paths(noise_path, clean_path, base_rf)
        try:
            (X_sw, Y_sw), new_shape = maybe_pack_superwindows(X, Y, (base_rf, 32), config, var)
        except RuntimeError as e:
            if "SW_NO_SAMPLES_LOCKED" in str(e):
                continue
            else:
                raise
        rf_candidate, _ = new_shape
        if rf_candidate != model_rf:
            continue

        X_sw = to_numpy(X_sw).astype(np.float32, copy=False)
        Y_sw = to_numpy(Y_sw).astype(np.float32, copy=False)
        N = X_sw.shape[0]
        if N == 0:
            continue

        # Prepare adjacency config (once per file) if needed
        if use_gnn:
            adj_cfg_raw = config.get("adjacency", {})
            a_cfg = AdjacencyConfig(
                bit_order=adj_cfg_raw.get("bit_order", "msb_first"),
                add_identity_for_unchanged=bool(adj_cfg_raw.get("add_identity_for_unchanged", True)),
                bucket_persistence=float(adj_cfg_raw.get("bucket_persistence", 1.0)),
                dtype=np.dtype(adj_tf_dtype.as_numpy_dtype.name),
            )

        # Iterate batches
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            Xb = X_sw[start:end]
            Yb = Y_sw[start:end]

            if use_gnn:
                Ab = build_interlayer_adjacency(Xb, cfg=a_cfg)  # (B, T-1, V, V)
                feed = _make_feed(vae.encoder, Xb, Ab.astype(adj_tf_dtype.as_numpy_dtype, copy=False))
            else:
                feed = _make_feed(vae.encoder, Xb, None)

            # Forward
            y_pred_full = vae(feed, training=False).numpy()  # (B, T, 32)
            y_true_full = Yb

            # Center slices
            y_pred_c = y_pred_full[:, centers, :]  # (B, C, 32)
            y_true_c = y_true_full[:, centers, :]  # (B, C, 32)

            # Flatten centers and decode
            pred_bits = y_pred_c.reshape(-1, 32)
            true_bits = y_true_c.reshape(-1, 32)

            pred_float = _bits_to_float_numpy(pred_bits).astype(np.float64, copy=False)
            targ_float = _bits_to_float_numpy(true_bits).astype(np.float64, copy=False)

            # Optional clipping
            if clip_range is not None:
                lo, hi = float(clip_range[0]), float(clip_range[1])
                np.clip(pred_float, lo, hi, out=pred_float)
                np.clip(targ_float, lo, hi, out=targ_float)

            # Accumulate SSE
            residual = targ_float - pred_float
            sse += float(np.sum(residual * residual))
            n_total += pred_float.size

            # Cleanup
            if use_gnn:
                del Ab
            del Xb, Yb, y_pred_full, y_true_full, y_pred_c, y_true_c, pred_bits, true_bits, pred_float, targ_float
            gc.collect()

        del X, Y, X_sw, Y_sw
        gc.collect()

    if n_total == 0:
        raise RuntimeError("No valid samples for evaluation.")
    return float(np.sqrt(sse / n_total))

