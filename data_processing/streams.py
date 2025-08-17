# data_processing/streams.py
import gc
from typing import Iterable
import numpy as np
import tensorflow as tf

from utils.misc import to_numpy
from utils.config_io import variant_name
from data_processing.loader import load_one_pair_by_paths
from data_processing.packing import maybe_pack_superwindows
from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency

def make_batch_stream_cnn(
    file_pairs: Iterable[tuple[str, str]],
    config: dict,
    model_rf: int,
    batch_size: int,
    shuffle_files: bool = True,
    seed: int = 1337,
) -> tf.data.Dataset:
    rng = np.random.RandomState(seed)
    var = variant_name(config["model_type"])
    base_rf = int(config["receptive_field_base"])

    def gen():
        while True:
            order = np.arange(len(file_pairs))
            if shuffle_files:
                rng.shuffle(order)
            pairs = list(file_pairs)

            for idx in order:
                noise_path, clean_path = pairs[idx]
                X, Y, _ = load_one_pair_by_paths(noise_path, clean_path, base_rf)
                try:
                    (X_sw, Y_sw), new_shape = maybe_pack_superwindows(X, Y, (base_rf, 32), config, var)
                except RuntimeError as e:
                    if "SW_NO_SAMPLES_LOCKED" in str(e):
                        continue
                    raise
                rf_candidate, _ = new_shape
                if int(rf_candidate) != int(model_rf):
                    del X, Y; gc.collect(); continue

                X_sw = to_numpy(X_sw).astype(np.float32, copy=False)
                Y_sw = to_numpy(Y_sw).astype(np.float32, copy=False)
                N = int(X_sw.shape[0])
                if N == 0:
                    del X, Y, X_sw, Y_sw; gc.collect(); continue

                perm = rng.permutation(N)
                for i in range(0, N, batch_size):
                    sl = perm[i:i+batch_size]
                    if sl.size < batch_size:
                        break
                    yield X_sw[sl], Y_sw[sl]

                del X, Y, X_sw, Y_sw; gc.collect()

    output_sig = (
        tf.TensorSpec(shape=(None, model_rf, 32), dtype=tf.float32),
        tf.TensorSpec(shape=(None, model_rf, 32), dtype=tf.float32),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=output_sig).prefetch(tf.data.AUTOTUNE)

def make_batch_stream_gnn(
    file_pairs: Iterable[tuple[str, str]],
    config: dict,
    model_rf: int,
    V: int,
    batch_size: int,
    adj_tf_dtype: tf.dtypes.DType = tf.float16,
    shuffle_files: bool = True,
    seed: int = 1337,
) -> tf.data.Dataset:
    rng = np.random.RandomState(seed)
    var = variant_name(config["model_type"])
    adj_cfg_raw = dict(config.get("adjacency", {}))
    base_rf = int(config["receptive_field_base"])

    def _adj_cfg():
        return AdjacencyConfig(
            bit_order=adj_cfg_raw.get("bit_order", "msb_first"),
            add_identity_for_unchanged=bool(adj_cfg_raw.get("add_identity_for_unchanged", True)),
            bucket_persistence=float(adj_cfg_raw.get("bucket_persistence", 1.0)),
            dtype=np.dtype(adj_tf_dtype.as_numpy_dtype.name),
        )

    def gen():
        while True:
            order = np.arange(len(file_pairs))
            if shuffle_files:
                rng.shuffle(order)
            pairs = list(file_pairs)

            for idx in order:
                noise_path, clean_path = pairs[idx]
                X, Y, _ = load_one_pair_by_paths(noise_path, clean_path, base_rf)
                try:
                    (X_sw, Y_sw), new_shape = maybe_pack_superwindows(X, Y, (base_rf, 32), config, var)
                except RuntimeError as e:
                    if "SW_NO_SAMPLES_LOCKED" in str(e):
                        continue
                    raise
                rf_candidate, _ = new_shape
                if int(rf_candidate) != int(model_rf):
                    del X, Y; gc.collect(); continue

                X_sw = to_numpy(X_sw).astype(np.float32, copy=False)
                Y_sw = to_numpy(Y_sw).astype(np.float32, copy=False)
                N = int(X_sw.shape[0])
                if N == 0:
                    del X, Y, X_sw, Y_sw; gc.collect(); continue

                cfg = _adj_cfg()
                perm = rng.permutation(N)
                for i in range(0, N, batch_size):
                    sl = perm[i:i+batch_size]
                    if sl.size < batch_size:
                        break
                    Xb = X_sw[sl]; Yb = Y_sw[sl]
                    Ab = build_interlayer_adjacency(Xb, cfg=cfg)
                    yield (Xb, Ab.astype(adj_tf_dtype.as_numpy_dtype)), Yb

                del X, Y, X_sw, Y_sw; gc.collect()

    output_sig = (
        (
            tf.TensorSpec(shape=(None, model_rf, 32), dtype=tf.float32),
            tf.TensorSpec(shape=(None, model_rf-1, V, V), dtype=adj_tf_dtype),
        ),
        tf.TensorSpec(shape=(None, model_rf, 32), dtype=tf.float32),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=output_sig).prefetch(tf.data.AUTOTUNE)
