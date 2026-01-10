# models/gnn.py
from __future__ import annotations

from typing import Optional, Dict, Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Preferred: use the adjacency-driven branch that already supports word-nodes + attn pooling
from models.gnn_blocks import build_gnn_branch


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
            attention_axes=(1,),  # time axis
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
        self.ff1 = layers.Dense(int(self.ff_dim), activation="gelu", name=f"{self.name}_ff1")
        self.ff2 = layers.Dense(c, name=f"{self.name}_ff2")
        super().build(input_shape)

    @staticmethod
    def _band_mask(T, window):
        r = tf.range(T)
        band = tf.abs(r[:, None] - r[None, :]) <= tf.cast(window // 2, r.dtype)
        return tf.cast(band, tf.bool)

    def call(self, x, training=False, mask=None):
        T = tf.shape(x)[1]
        band = self._band_mask(T, self.window)  # (T, T) bool
        band_b = tf.broadcast_to(band, [tf.shape(x)[0], T, T])  # (B, T, T)

        attn = self.mha(x, x, attention_mask=band_b, training=training)  # (B, T, C)

        y = self.ln1(x + self.drop(attn, training=training))
        z = self.ff2(self.drop(self.ff1(y), training=training))
        out = self.ln2(y + self.drop(z, training=training))
        return out

    def compute_output_shape(self, input_shape):
        return input_shape


# ====================================
# Helper config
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


def _time_pool(seq_btd, mode: str = "mean", name: str = "time_pool"):
    """
    seq_btd: (B, T, D)
    returns: (B, D)
    """
    m = (mode or "mean").lower().strip()
    if m == "sum":
        return layers.Lambda(lambda t: tf.reduce_sum(t, axis=1), name=f"{name}_sum")(seq_btd)
    # default mean
    return layers.Lambda(lambda t: tf.reduce_mean(t, axis=1), name=f"{name}_mean")(seq_btd)


# ====================================
# Public builders used by encoder/VAE
# ====================================
def build_gnn_sequence_encoder(config: Dict[str, Any], x_in, a_in, return_sequence: Optional[bool] = None):
    """
    Preferred implementation:
      - Uses models.gnn_blocks.build_gnn_branch() for the GNN sequence
      - Supports BOTH:
          (A) word-nodes from bits_bt32 + gnn_wording.mode (4x8 or sign/exp/frac padded)
          (B) legacy 32-bit-nodes by passing node_x=(B,T,32,1)

    Args:
      x_in: (B, T, 32) bits
      a_in: (B, T-1, N, N) inter-layer adjacency mapping nodes at t-1 -> nodes at t
      return_sequence: if True returns (B, T-1, D); else pooled (B, D)
    """
    enc_cfg = config.get("encoder", {}) or {}
    out_dim = int(enc_cfg.get("gnn_out_dim", enc_cfg.get("d_model", 128)))

    # Decide whether to feed build_gnn_branch() with word nodes or 32-bit nodes.
    # If gnn_wording.mode is set, gnn_blocks will build nodes from bits_bt32.
    gnn_wording = config.get("gnn_wording", {}) or {}
    mode = str(gnn_wording.get("mode", "")).lower().strip()

    if mode in ("four_8bit_words", "sign_exp_frac_padded"):
        # Word-node path: let build_gnn_branch() construct node_x from bits
        gnn_seq = build_gnn_branch(
            a_in,
            out_dim=out_dim,
            name_prefix=enc_cfg.get("name_prefix", "gnn"),
            bits_bt32=x_in,
            cfg=config,
        )  # (B, T-1, out_dim)
    else:
        # Legacy 32-bit-nodes path: provide node_x explicitly as (B,T,32,1)
        node_x = layers.Lambda(lambda b: tf.expand_dims(tf.cast(b, tf.float32), axis=-1),
                               name="bits_as_nodes")(x_in)  # (B,T,32,1)

        gnn_seq = build_gnn_branch(
            a_in,
            out_dim=out_dim,
            name_prefix=enc_cfg.get("name_prefix", "gnn"),
            node_x=node_x,
            cfg=config,
        )  # (B, T-1, out_dim)

    if return_sequence:
        return gnn_seq

    # Pool over time to a single vector
    readout_time = str(enc_cfg.get("time_readout", "mean")).lower().strip()
    gnn_vec = _time_pool(gnn_seq, mode=readout_time, name="gnn_time_readout")
    return gnn_vec


def build_gnn_backbone(config: Dict[str, Any], return_sequence: Optional[bool] = None):
    """
    Back-compat wrapper: create Inputs and return ([x_in, a_in], features)
    """
    rf = int(config["receptive_field"])
    enc_cfg = config.get("encoder", {}) or {}

    # N comes from encoder.gnn_input_shape if present, else infer from gnn_wording default:
    # - four_8bit_words -> 4
    # - sign_exp_frac_padded -> 5
    # - else legacy bits -> 32
    gnn_wording = config.get("gnn_wording", {}) or {}
    mode = str(gnn_wording.get("mode", "")).lower().strip()

    if isinstance(enc_cfg.get("gnn_input_shape"), (list, tuple)) and len(enc_cfg["gnn_input_shape"]) >= 3:
        N = int(enc_cfg["gnn_input_shape"][1])
    else:
        if mode == "sign_exp_frac_padded":
            N = 5
        elif mode == "four_8bit_words":
            N = 4
        else:
            N = 32

    x_in = keras.Input(shape=(rf, 32), name="x_in")
    a_in = keras.Input(shape=(rf - 1, N, N), name="adj_in")

    feats = build_gnn_sequence_encoder(config, x_in, a_in, return_sequence=return_sequence)
    return [x_in, a_in], feats


def apply_local_attn(features, config: Dict[str, Any]):
    """
    Apply local temporal attention to encoder features.
    Accepts either (B, D) or (B, T, D). If (B, D), adds a length-1 time axis.
    """
    attn_cfg = _attn_cfg_from_config(config)

    def _ensure_3d(t):
        s = getattr(t, "shape", None)
        if s is not None and len(s) == 3:
            return t
        return tf.expand_dims(t, axis=1)  # (B, 1, D)

    feat_seq = layers.Lambda(_ensure_3d, name="expand_time")(features)

    attn = LocalSelfAttention1D(
        window=int(attn_cfg.get("window", 9)),
        num_heads=int(attn_cfg.get("num_heads", 4)),
        key_dim=int(attn_cfg.get("key_dim", 32)),
        ff_dim=int(attn_cfg.get("ff_dim", 64)),
        dropout=float(attn_cfg.get("dropout", 0.1)),
        name="gnn_local_attn",
    )(feat_seq)

    def _maybe_squeeze(t):
        s = getattr(t, "shape", None)
        if s is not None and len(s) == 3 and s[1] == 1:
            return tf.squeeze(t, axis=1)  # (B, D)
        return t

    return layers.Lambda(_maybe_squeeze, name="squeeze_time")(attn)
