# models/transformer_layers.py
from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
from keras import layers

try:
    # Keras 3
    from keras.saving import register_keras_serializable
except Exception:  # pragma: no cover (older TF/Keras)
    # TF 2.x fallback
    from tensorflow.keras.utils import register_keras_serializable  # type: ignore

__all__ = [
    "SinePositionalEncoding",
    "add_local_attention",
    "add_cross_modal_attention",
]

@register_keras_serializable(package="Custom")
@register_keras_serializable(package="ANT", name="SinePositionalEncoding")
class SinePositionalEncoding(layers.Layer):
    """
    Classic sinusoidal PE (Vaswani et al.) added to (B, T, D).
    Broadcast-safe: stores table as (1, L, D) and casts to x.dtype at call().
    """
    def __init__(self, d_model: int, max_len: int = 4096, name: str = "posenc", **kwargs):
        super().__init__(name=name, **kwargs)
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.supports_masking = True  # PE should not break masks

    def build(self, input_shape):
        # Precompute table (L, D) in float32; we cast to x.dtype at call()
        pos = tf.range(self.max_len, dtype=tf.float32)[:, tf.newaxis]   # (L, 1)
        i   = tf.range(self.d_model, dtype=tf.float32)[tf.newaxis, :]   # (1, D)
        angle_rates = 1.0 / tf.pow(10000.0, (2.0 * tf.floor(i / 2.0)) / tf.cast(self.d_model, tf.float32))
        angles = pos * angle_rates                                       # (L, D)

        sin = tf.sin(angles[:, 0::2])
        cos = tf.cos(angles[:, 1::2])
        pe  = tf.reshape(tf.stack([sin, cos], axis=-1), [self.max_len, -1])[:, : self.d_model]  # (L, D)

        # Store as (1, L, D) constant for clean broadcasting over batch
        self._pe = tf.constant(pe[tf.newaxis, ...], dtype=tf.float32)   # (1, L, D)
        super().build(input_shape)

    def call(self, x):
        # x: (B, T, D)
        T = tf.shape(x)[1]
        pe = tf.cast(self._pe[:, :T, :], x.dtype)                        # (1, T, D)
        return x + pe

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "d_model": self.d_model,
            "max_len": self.max_len,
            "name": self.name,
        })
        return cfg


# =========================
# Local (self) attention
# =========================
def add_local_attention(
    x,
    *,
    num_heads: int = 4,
    d_model: int = 128,
    ff_dim: int = 256,
    dropout: float = 0.1,
    name: str = "local_attn",
):
    """
    Lightweight Transformer block over time.
    Accepts rank-2 (B, D) -> (B, 1, D) or rank-3 (B, T, D).
    Returns (B, T, d_model).
    """
    if len(x.shape) == 2:
        # (B, D) -> (B, 1, D)  (time=1, features=D)
        x = layers.Reshape((1, -1), name=f"{name}_ensure_time")(x)
    elif len(x.shape) != 3:
        raise ValueError(f"{name} expects rank-2 or rank-3 tensor, got rank-{len(x.shape)} with shape {x.shape}")

    h = layers.Dense(d_model, name=f"{name}_proj")(x)
    h = SinePositionalEncoding(d_model, name=f"{name}_pe")(h)

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(1, d_model // max(1, num_heads)),
        dropout=dropout,
        attention_axes=(1,),  # attend over time axis
        name=f"{name}_mha",
    )(query=h, value=h, key=h)

    h = layers.Add(name=f"{name}_res1")([h, attn])
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(h)

    f = layers.Dense(ff_dim, activation="relu", name=f"{name}_ffn1")(h)
    f = layers.Dropout(dropout, name=f"{name}_drop")(f)
    f = layers.Dense(d_model, name=f"{name}_ffn2")(f)

    y = layers.Add(name=f"{name}_res2")([h, f])
    y = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(y)
    return y  # (B, T, d_model)


# =========================
# Cross-modal attention
# =========================
def add_cross_modal_attention(
    cnn_seq,
    gnn_seq,
    *,
    num_heads: int = 4,
    d_model: int = 256,
    ff_dim: int = 512,
    dropout: float = 0.1,
    name: str = "xattn",
):
    """
    Cross-attention where the CNN stream attends to the GNN stream over time.

      cnn_seq: (B, T, Fc) or (B, Fc)
      gnn_seq: (B, T, Fg) or (B, Fg)

    Returns:
      (B, T, d_model)
    """
    if len(cnn_seq.shape) == 2:
        # (B, Fc) -> (B, 1, Fc)
        cnn_seq = layers.Reshape((1, -1), name=f"{name}_cnn_expand")(cnn_seq)
    if len(gnn_seq.shape) == 2:
        # (B, Fg) -> (B, 1, Fg)
        gnn_seq = layers.Reshape((1, -1), name=f"{name}_gnn_expand")(gnn_seq)
    if len(cnn_seq.shape) != 3 or len(gnn_seq.shape) != 3:
        raise ValueError(f"{name} expects rank-3 sequences: got {cnn_seq.shape=} and {gnn_seq.shape=}")

    # Enforce same time dimension when statically known
    if (cnn_seq.shape[1] is not None) and (gnn_seq.shape[1] is not None) and (cnn_seq.shape[1] != gnn_seq.shape[1]):
        raise ValueError(f"{name}: time dims must match, got {cnn_seq.shape[1]} vs {gnn_seq.shape[1]}")

    q  = layers.Dense(d_model, name=f"{name}_cnn_proj")(cnn_seq)  # (B, T, d)
    kv = layers.Dense(d_model, name=f"{name}_gnn_proj")(gnn_seq)  # (B, T, d)

    # Positional encodings for both streams
    q  = SinePositionalEncoding(d_model, name=f"{name}_q_pe")(q)
    kv = SinePositionalEncoding(d_model, name=f"{name}_kv_pe")(kv)

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(1, d_model // max(1, num_heads)),
        dropout=dropout,
        attention_axes=(1,),  # attend over time axis
        name=f"{name}_mha",
    )(query=q, value=kv, key=kv)

    h = layers.Add(name=f"{name}_res1")([q, attn])
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(h)

    f = layers.Dense(ff_dim, activation="relu", name=f"{name}_ffn1")(h)
    f = layers.Dropout(dropout, name=f"{name}_drop")(f)
    f = layers.Dense(d_model, name=f"{name}_ffn2")(f)

    y = layers.Add(name=f"{name}_res2")([h, f])
    y = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(y)
    return y  # (B, T, d_model)
