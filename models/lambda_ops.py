# models/lambda_ops.py
from __future__ import annotations
import tensorflow as tf
from keras.saving import register_keras_serializable

__all__ = [
    "_maybe_squeeze",
    "_ensure_3d",
    "ensure_3d",
    "expand_time_axis",
    "identity",
]

@register_keras_serializable(package="ANT", name="_maybe_squeeze")
def _maybe_squeeze(x, axis: int = 1):
    """
    If input is (B, 1, F) squeeze time axis -> (B, F).
    Otherwise return x unchanged. Works with dynamic shapes.
    """
    x = tf.convert_to_tensor(x)
    rank = tf.rank(x)

    def _if_rank3():
        dim = tf.shape(x)[axis]
        return tf.cond(
            tf.equal(dim, 1),
            lambda: tf.squeeze(x, axis=axis),
            lambda: x,
        )

    return tf.cond(tf.equal(rank, 3), _if_rank3, lambda: x)


# --- Friendly aliases used by some older SavedModels ---

@register_keras_serializable(package="ANT", name="_ensure_3d")
def _ensure_3d(x):
    """
    If input is [B, F] -> expand to [B, 1, F]; otherwise return as-is.
    """
    x = tf.convert_to_tensor(x)
    return tf.cond(
        tf.equal(tf.rank(x), 2),
        lambda: tf.expand_dims(x, axis=1),
        lambda: x,
    )

@register_keras_serializable(package="ANT", name="ensure_3d")
def ensure_3d(x):  # alias
    return _ensure_3d(x)

@register_keras_serializable(package="ANT", name="expand_time_axis")
def expand_time_axis(x):  # alias
    return _ensure_3d(x)

@register_keras_serializable(package="ANT", name="identity")
def identity(x):
    return tf.identity(x)

