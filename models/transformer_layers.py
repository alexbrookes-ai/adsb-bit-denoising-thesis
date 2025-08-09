import tensorflow as tf
from keras import layers

class SinePositionalEncoding(layers.Layer):
    """Classic sinusoidal PE (Vaswani et al.) added to (B,T,D)."""
    def __init__(self, d_model: int, max_len: int = 2048, name: str = "posenc", **kwargs):
        super().__init__(name=name, **kwargs)
        self.d_model = d_model
        self.max_len = max_len

    def build(self, input_shape):
        # Precompute table (max_len, d_model)
        pos = tf.range(self.max_len, dtype=tf.float32)[:, tf.newaxis]  # (L,1)
        i = tf.range(self.d_model, dtype=tf.float32)[tf.newaxis, :]    # (1,D)
        angle_rates = 1.0 / tf.pow(10000.0, (2 * (i // 2)) / tf.cast(self.d_model, tf.float32))
        angles = pos * angle_rates  # (L,D)
        # apply sin to even idx; cos to odd idx
        sin = tf.sin(angles[:, 0::2])
        cos = tf.cos(angles[:, 1::2])
        # interleave back to (L,D)
        pe = tf.reshape(tf.stack([sin, cos], axis=-1), [self.max_len, -1])
        pe = pe[:, : self.d_model]
        self.pe = tf.Variable(pe, trainable=False, name="pe")

    def call(self, x):
        # x: (B,T,D)
        T = tf.shape(x)[1]
        return x + self.pe[:T, :]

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
    if len(x.shape) == 2:
        x = layers.Reshape((-1, 1), name=f"{name}_ensure_feat")(x)
    elif len(x.shape) != 3:
        raise ValueError(f"{name} expects rank-2 or rank-3 tensor, got rank-{len(x.shape)} with shape {x.shape}")

    h = layers.Dense(d_model, name=f"{name}_proj")(x)
    h = SinePositionalEncoding(d_model, name=f"{name}_pe")(h)  # << add PE

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout,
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
    d_model: int = 256,     # bump default a bit
    ff_dim: int = 512,      # bump FF a bit to match
    dropout: float = 0.1,
    name: str = "xattn",
):
    """
    CNN attends to GNN over time.
      cnn_seq: (B, T, Fc)
      gnn_seq: (B, T, Fg)
    Returns: (B, T, d_model)
    """
    if len(cnn_seq.shape) == 2:
        cnn_seq = layers.Reshape((-1, 1), name=f"{name}_cnn_expand")(cnn_seq)
    if len(gnn_seq.shape) == 2:
        gnn_seq = layers.Reshape((-1, 1), name=f"{name}_gnn_expand")(gnn_seq)
    if len(cnn_seq.shape) != 3 or len(gnn_seq.shape) != 3:
        raise ValueError(f"{name} expects rank-3 sequences: got {cnn_seq.shape=} and {gnn_seq.shape=}")

    if (cnn_seq.shape[1] is not None) and (gnn_seq.shape[1] is not None) and (cnn_seq.shape[1] != gnn_seq.shape[1]):
        raise ValueError(f"{name}: time dims must match, got {cnn_seq.shape[1]} vs {gnn_seq.shape[1]}")

    q = layers.Dense(d_model, name=f"{name}_cnn_proj")(cnn_seq)  # (B, T, d)
    kv = layers.Dense(d_model, name=f"{name}_gnn_proj")(gnn_seq) # (B, T, d)

    # Add positional info to both streams
    q = SinePositionalEncoding(d_model, name=f"{name}_q_pe")(q)
    kv = SinePositionalEncoding(d_model, name=f"{name}_kv_pe")(kv)

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout,
        name=f"{name}_mha",
    )(query=q, value=kv, key=kv)  # (B, T, d)

    h = layers.Add(name=f"{name}_res1")([q, attn])
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(h)

    f = layers.Dense(ff_dim, activation="relu", name=f"{name}_ffn1")(h)
    f = layers.Dropout(dropout, name=f"{name}_drop")(f)
    f = layers.Dense(d_model, name=f"{name}_ffn2")(f)

    y = layers.Add(name=f"{name}_res2")([h, f])
    y = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(y)
    return y  # (B, T, d_model)

