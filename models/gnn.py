# models/gnn.py
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf


# =========================
# Basic GNN building blocks
# =========================
class GraphConv(layers.Layer):
    def __init__(self, units, activation=None, dropout=0.0, layer_norm=False, **kw):
        super().__init__(**kw)
        self.units = int(units)
        self.lin = layers.Dense(self.units, use_bias=False, name=f"{self.name}_lin")
        self.act = layers.LeakyReLU(0.1) if activation in (None, "leaky_relu") else layers.Activation(activation)
        self.do = layers.Dropout(dropout, name=f"{self.name}_drop")
        self.ln = layers.LayerNormalization(name=f"{self.name}_ln") if layer_norm else None

    def call(self, inputs, training=False):
        # X: (B, T-1, V, F), A: (B, T-1, V, V)
        X, A = inputs
        H = self.lin(X)                                  # (B, T-1, V, U)
        # messages v -> w : sum_v A[v,w] * H[v,:]
        H = tf.einsum("btvw,btvu->btwu", A, H)           # (B, T-1, V, U)
        if self.ln is not None:
            H = self.ln(H)
        H = self.act(H)
        H = self.do(H, training=training)
        return H


def make_gnn_stack(hidden_dims, num_layers, activation, dropout, layer_norm):
    stack = []
    for i in range(int(num_layers)):
        units = hidden_dims[min(i, len(hidden_dims) - 1)]
        stack.append(
            GraphConv(units, activation=activation, dropout=dropout,
                      layer_norm=layer_norm, name=f"gconv_{i+1}")
        )
    return stack


class TemporalReadout(layers.Layer):
    """Pool nodes per timestep then pool over time. mode='mean' or 'attn'."""
    def __init__(self, mode="mean", **kw):
        super().__init__(**kw)
        self.mode = mode
        if mode == "attn":
            self.score = layers.Dense(1, name=f"{self.name}_score")
            self.softmax_nodes = layers.Softmax(axis=2, name=f"{self.name}_softmax")

    def call(self, seq_nodes):
        # seq_nodes: (B, T-1, V, D)
        if self.mode == "attn":
            q = self.score(seq_nodes)                        # (B, T-1, V, 1)
            w = self.softmax_nodes(q)                        # (B, T-1, V, 1)
            h_t = tf.reduce_sum(w * seq_nodes, axis=2)       # (B, T-1, D)
        else:
            h_t = tf.reduce_mean(seq_nodes, axis=2)          # (B, T-1, D)
        h = tf.reduce_mean(h_t, axis=1)                      # (B, D)
        return h


# ================================================
# Local temporal self-attention (vectorized, band)
# ================================================
class LocalSelfAttention1D(layers.Layer):
    """
    Local self-attention over time axis using an attention band mask.
    Input:  (B, T, C)
    Output: (B, T, C)
    """
    def __init__(self, window=9, num_heads=4, key_dim=32, ff_dim=64, dropout=0.1, **kw):
        super().__init__(**kw)
        self.window = int(window)
        self.num_heads = int(num_heads)
        self.key_dim = int(key_dim)
        self.ff_dim = int(ff_dim)
        self.dropout = float(dropout)

        self.mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            dropout=self.dropout,
            attention_axes=(1,),          # attend along time
            name=f"{self.name}_mha",
        )
        self.ln1 = layers.LayerNormalization(epsilon=1e-5, name=f"{self.name}_ln1")
        self.ln2 = layers.LayerNormalization(epsilon=1e-5, name=f"{self.name}_ln2")
        self.drop = layers.Dropout(self.dropout, name=f"{self.name}_drop")

        self.ff1 = None
        self.ff2 = None
        self.supports_masking = True

    def build(self, input_shape):
        c = int(input_shape[-1])
        hidden = max(self.ff_dim, 4 * c)
        self.ff1 = layers.Dense(hidden, activation="gelu", name=f"{self.name}_ff1")
        self.ff2 = layers.Dense(c, name=f"{self.name}_ff2")
        super().build(input_shape)

    @staticmethod
    def _band_mask(T, window):
        # (T, T) boolean mask; True = allowed attention
        r = tf.range(T)
        band = tf.abs(r[:, None] - r[None, :]) <= tf.cast(window // 2, r.dtype)
        return tf.cast(band, tf.bool)

    def call(self, x, training=False, mask=None):
        # x: (B, T, C)
        T = tf.shape(x)[1]
        band = self._band_mask(T, self.window)                # (T, T) bool
        # Keras MHA expects broadcastable masks; expand to (B, T, T)
        band_b = tf.broadcast_to(band, [tf.shape(x)[0], T, T])
        attn = self.mha(x, x, attention_mask=band_b, training=training)  # (B, T, C)

        y = self.ln1(x + self.drop(attn, training=training))
        z = self.ff2(self.drop(self.ff1(y), training=training))
        out = self.ln2(y + self.drop(z, training=training))
        return out

    def compute_output_shape(self, input_shape):
        return input_shape


# ====================================
# Public builders used by encoder/VAE
# ====================================
def _attn_cfg_from_config(config: dict) -> dict:
    # Prefer top-level 'attn', fall back to 'encoder' keys if present
    if isinstance(config.get("attn"), dict):
        return config["attn"]
    enc = config.get("encoder") or {}
    keys = ("window", "num_heads", "key_dim", "ff_dim", "dropout")
    if any(k in enc for k in keys):
        return {k: enc.get(k) for k in keys if k in enc}
    return {}


def build_gnn_sequence_encoder(config, x_in, a_in, return_sequence=None):
    """
    Build a GNN over (x_in, a_in).

    Args:
      x_in: Keras/Tensor, shape (B, T, 32)
      a_in: Keras/Tensor, shape (B, T-1, V, V)
      return_sequence: if True, returns (B, T-1, D); else pooled (B, D)

    Returns:
      features: (B, T-1, D) or (B, D)
    """
    rf = int(config["receptive_field"])
    enc_cfg = config.get("encoder", {}) or {}

    # Infer V from a_in if possible, else from config fallback
    a_shape = a_in.shape
    V = int(a_shape[-1]) if a_shape[-1] is not None else int(enc_cfg.get("gnn_input_shape", [rf - 1, 35, 35])[1])

    # Node features from bits; align to V
    x_bits = x_in[:, :-1, :]  # (B, T-1, 32)
    if V != 32:
        if V > 32:
            pad = V - 32
            x_bits = layers.Lambda(lambda t: tf.pad(t, [[0, 0], [0, 0], [0, pad]]),
                                   name="pad_nodes_to_V")(x_bits)
        else:
            x_bits = layers.Lambda(lambda t: t[:, :, :V], name="crop_nodes_to_V")(x_bits)

    x_bits = layers.Lambda(lambda t: tf.expand_dims(t, -1), name="add_feat_dim")(x_bits)  # (B, T-1, V, 1)

    g_stack = make_gnn_stack(
        hidden_dims=enc_cfg.get("gnn_hidden_dims", [64, 64]),
        num_layers=int(enc_cfg.get("gnn_num_layers", 2)),
        activation=enc_cfg.get("gnn_activation", "leaky_relu"),
        dropout=float(enc_cfg.get("gnn_dropout", 0.2)),
        layer_norm=bool(enc_cfg.get("gnn_layer_norm", True)),
    )

    h = x_bits
    for layer in g_stack:
        h = layer([h, a_in])  # (B, T-1, V, D)

    # nodes -> time sequence
    h_seq = layers.Lambda(lambda t: tf.reduce_mean(t, axis=2), name="node_mean")(h)  # (B, T-1, D)

    if return_sequence:
        return h_seq

    # time sequence -> vector
    readout_mode = enc_cfg.get("readout", "mean")
    if readout_mode == "attn":
        h_vec = TemporalReadout(mode="attn", name="temporal_readout_attn")(h)
    else:
        h_vec = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1), name="time_mean")(h_seq)
    return h_vec


def build_gnn_backbone(config, return_sequence=None):
    """
    Back-compat wrapper that creates Inputs and returns ([x_in, a_in], features).
    Prefer using build_gnn_sequence_encoder with existing Inputs from your factory.
    """
    rf = int(config["receptive_field"])
    enc_cfg = config.get("encoder", {}) or {}
    V = int(enc_cfg.get("gnn_input_shape", [rf - 1, 35, 35])[1])

    x_in = keras.Input(shape=(rf, 32), name="x_in")
    a_in = keras.Input(shape=(rf - 1, V, V), name="adj_in")

    feats = build_gnn_sequence_encoder(config, x_in, a_in, return_sequence=return_sequence)
    return [x_in, a_in], feats


def apply_local_attn(features, config):
    """
    Apply local temporal attention to encoder features.
    Accepts either (B, D) or (B, T, D). If (B, D), we add a length-1 time axis.
    """
    attn_cfg = _attn_cfg_from_config(config)

    # Ensure a 3D sequence tensor
    def _ensure_3d(t):
        s = getattr(t, "shape", None)
        if s is not None and len(s) == 3:
            return t
        return tf.expand_dims(t, axis=1)  # (B, 1, D)

    feat_seq = layers.Lambda(_ensure_3d, name="expand_time")(features)  # (B, T, D) with T>=1

    attn = LocalSelfAttention1D(
        window=int(attn_cfg.get("window", 9)),
        num_heads=int(attn_cfg.get("num_heads", 4)),
        key_dim=int(attn_cfg.get("key_dim", 32)),
        ff_dim=int(attn_cfg.get("ff_dim", 64)),
        dropout=float(attn_cfg.get("dropout", 0.1)),
        name="gnn_local_attn",
    )(feat_seq)

    # Squeeze back only if T==1; otherwise keep sequence
    def _maybe_squeeze(t):
        s = getattr(t, "shape", None)
        if s is not None and len(s) == 3 and s[1] == 1:
            return tf.squeeze(t, axis=1)  # (B, D)
        return t

    return layers.Lambda(_maybe_squeeze, name="squeeze_time")(attn)
