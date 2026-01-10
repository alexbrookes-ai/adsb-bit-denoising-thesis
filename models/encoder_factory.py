# models/encoder_factory.py
from __future__ import annotations
from typing import List, Tuple, Dict, Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Optional helpers
try:
    from models.transformer_layers import add_cross_modal_attention, add_local_attention
except Exception:
    add_cross_modal_attention = None
    add_local_attention = None

from models.gnn import build_gnn_sequence_encoder, apply_local_attn


# -------------------------
# 2D CNN backbone (grid -> seq)
# -------------------------
def _cnn_backbone_2d_seq(x_in: tf.Tensor, config: dict, name: str = "cnn2d") -> tf.Tensor:
    """
    True 2D CNN over (time, bit) grid.

    Input:  (B, T, 32)
    Grid:   (B, T, 32, 1)
    Output: (B, T, D)  sequence features (time preserved)

    Branches:
      - (k,1): time-only per-bit
      - (1,k): bit-only at fixed time
      - (k,k): local time×bit neighborhood
      - dilated (k,1): longer temporal context cheaply
    """
    d_model = int(config.get("cnn_d_model", 128))
    dropout = float(config.get("cnn_dropout", 0.1))

    l2v = float(config.get("cnn_l2", 1e-4))
    l2 = regularizers.l2(l2v) if l2v and l2v > 0 else None

    # kernels / filters (optional knobs)
    k_time1 = int(config.get("cnn_time_k1", 5))
    k_time2 = int(config.get("cnn_time_k2", 5))
    dil2 = int(config.get("cnn_time_dilation2", 2))
    k_bit = int(config.get("cnn_bit_k", 3))
    k_sq = int(config.get("cnn_square_k", 3))

    f_time = int(config.get("cnn_stem_filters_time", 32))
    f_bit = int(config.get("cnn_stem_filters_bit", 16))
    f_sq = int(config.get("cnn_stem_filters_square", 32))
    f_fuse = int(config.get("cnn_fuse_filters", 64))

    # Static reshape is safe in your pipeline (T and F are known)
    T = int(x_in.shape[1])
    F = int(x_in.shape[2])
    if F != 32:
        # still works for other F, but your project assumes 32-bit
        pass

    x = layers.Reshape((T, F, 1), name=f"{name}_to_hw1")(x_in)  # (B,T,32,1)

    # (k,1) time-only
    b_time = layers.Conv2D(
        f_time, (k_time1, 1), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_time{k_time1}"
    )(x)

    # dilated (k,1) time-only
    b_time_dil = layers.Conv2D(
        f_time, (k_time2, 1), padding="same", activation="relu",
        dilation_rate=(dil2, 1), kernel_regularizer=l2, name=f"{name}_time{k_time2}_dil{dil2}"
    )(x)

    # (1,k) bit-neighborhood
    b_bit = layers.Conv2D(
        f_bit, (1, k_bit), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_bit{k_bit}"
    )(x)

    # (k,k) local joint
    b_sq = layers.Conv2D(
        f_sq, (k_sq, k_sq), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_sq{k_sq}"
    )(x)

    # fuse
    h = layers.Concatenate(name=f"{name}_stem_concat")([b_time, b_time_dil, b_bit, b_sq])
    h = layers.Dropout(dropout, name=f"{name}_stem_drop")(h)
    h = layers.Conv2D(
        f_fuse, (1, 1), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_stem_fuse"
    )(h)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_stem_ln")(h)

    # deepen (still local)
    h = layers.Conv2D(
        f_fuse, (3, 3), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_deepen"
    )(h)
    h = layers.Dropout(dropout, name=f"{name}_post_drop")(h)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_post_ln")(h)

    # Compress bit-axis -> (B,T,C)
    # Using mean keeps the interface stable. Later we can do learned pooling over bits.
    h_seq = layers.Lambda(lambda t: tf.reduce_mean(t, axis=2), name=f"{name}_mean_bits")(h)

    # Project to d_model for attention compatibility
    h_seq = layers.Dense(d_model, activation="relu", name=f"{name}_proj")(h_seq)
    h_seq = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_proj_ln")(h_seq)

    return h_seq  # (B,T,d_model)


# --------------------------------
# Inputs builder (named Inputs)
# --------------------------------
def build_encoder_inputs(config: dict) -> List[tf.keras.Input]:
    """
    Create Keras Inputs for the chosen model_type.

    Returns:
      [x_in] for CNN-only
      [x_in, adj_in] for GNN / hybrid
    """
    enc_cfg = (config.get("encoder", {}) or {})

    if enc_cfg.get("input_shape") is not None:
        T, F = int(enc_cfg["input_shape"][0]), int(enc_cfg["input_shape"][1])
    elif enc_cfg.get("input_length") is not None:
        T, F = int(enc_cfg["input_length"]), 32
    elif config.get("input_shape") is not None:
        T, F = int(config["input_shape"][0]), int(config["input_shape"][1])
    else:
        T, F = int(config.get("receptive_field", 33)), 32

    x_in = keras.Input(shape=(T, F), name="x_in")

    model_type = str(config["model_type"])
    if model_type in ("cnn", "cnn_attn"):
        return [x_in]

    # GNN / hybrid needs adjacency
    enc_cfg = (config.get("encoder", {}) or {})
    gshape = enc_cfg.get("gnn_input_shape")
    if gshape is None:
        wording = (config.get("gnn_wording", {}) or {})
        mode = str(wording.get("mode", "four_8bit_words")).lower().strip()
        V_default = 5 if mode == "sign_exp_frac_padded" else 4
        V = int(enc_cfg.get("V", V_default))
        gshape = (T - 1, V, V)

    adj_in = keras.Input(shape=tuple(gshape), name="adj_in")
    return [x_in, adj_in]


# --------------------------------
# Encoder builder (unified)
# --------------------------------
def build_encoder(config: dict, inputs: List[tf.Tensor]) -> Tuple[tf.Tensor, Dict[str, Any]]:
    """
    Build the encoder trunk and return (features, meta).

    features: (B, T, D) or (B, D)
    meta:     dict with lightweight details
    """
    model_type = str(config["model_type"])
    x_in = inputs[0]

    T_from_input = int(x_in.shape[1]) if x_in.shape[1] is not None else int(config.get("receptive_field", 33))
    if "receptive_field" not in config:
        config["receptive_field"] = T_from_input
    T = int(config["receptive_field"])

    meta: Dict[str, Any] = {"type": model_type, "timesteps": T}

    # ------------- CNN-only -------------
    if model_type in ("cnn", "cnn_attn"):
        h_cnn = _cnn_backbone_2d_seq(x_in, config, name="cnn2d")
        meta["cnn_d_model"] = int(h_cnn.shape[-1]) if h_cnn.shape[-1] is not None else None

        if model_type == "cnn_attn":
            if add_local_attention is not None:
                attn_out = add_local_attention(
                    h_cnn,
                    num_heads=int(config.get("attn_num_heads", 4)),
                    d_model=int(config.get("attn_d_model", int(h_cnn.shape[-1] or 128))),
                    ff_dim=int(config.get("attn_ff_dim", 2 * int(h_cnn.shape[-1] or 128))),
                    dropout=float(config.get("attn_dropout", 0.1)),
                    name="cnn_local_attn",
                )
                if isinstance(attn_out, (list, tuple)):
                    cand = [o for o in attn_out if hasattr(o, "shape")]
                    if not cand:
                        raise ValueError("add_local_attention returned no tensor-like outputs.")
                    attn_out = cand[0]
                h_cnn = attn_out
            else:
                d = int(h_cnn.shape[-1] or 128)
                f = layers.Dense(2 * d, activation="relu", name="cnn_attn_ff1")(h_cnn)
                f = layers.Dropout(float(config.get("attn_dropout", 0.1)), name="cnn_attn_drop")(f)
                f = layers.Dense(d, name="cnn_attn_ff2")(f)
                h_cnn = layers.LayerNormalization(epsilon=1e-5, name="cnn_attn_ln")(h_cnn + f)

            meta["used_attn"] = True

        return h_cnn, meta  # (B, T, D)

    # ------------- GNN-only -------------
    if model_type in ("gnn", "gnn_attn"):
        assert len(inputs) == 2, "GNN variants require [x_in, adj_in]"
        adj_in = inputs[1]

        h_seq = build_gnn_sequence_encoder(config, x_in, adj_in, return_sequence=True)

        if model_type == "gnn_attn":
            h_seq = apply_local_attn(h_seq, config)
            meta["used_attn"] = True

        meta["gnn_seq"] = True
        return h_seq, meta

    # ------------- CNN + GNN (fusion) -------------
    if model_type in ("cnn_gnn", "cnn_gnn_attn"):
        assert len(inputs) == 2, "Hybrid variants require [x_in, adj_in]"
        adj_in = inputs[1]

        h_cnn = _cnn_backbone_2d_seq(x_in, config, name="cnn2d")
        h_gnn = build_gnn_sequence_encoder(config, x_in, adj_in, return_sequence=True)

        h_cnn_trim = layers.Lambda(lambda t: t[:, :-1, :], name="cnn_trim_to_Tm1")(h_cnn)

        if model_type == "cnn_gnn_attn":
            if add_cross_modal_attention is not None:
                h_fused = add_cross_modal_attention(
                    h_cnn_trim, h_gnn,
                    num_heads=int(config.get("attn_num_heads", 4)),
                    d_model=int(config.get("attn_d_model", 256)),
                    ff_dim=int(config.get("attn_ff_dim", 512)),
                    dropout=float(config.get("attn_dropout", 0.1)),
                    name="xattn"
                )
                if isinstance(h_fused, (list, tuple)):
                    cand = [o for o in h_fused if hasattr(o, "shape")]
                    if cand:
                        h_fused = cand[0]
            else:
                h_fused = layers.Concatenate(name="fuse_concat")([h_cnn_trim, h_gnn])
                d = int(h_fused.shape[-1] or 256)
                f = layers.Dense(d, activation="relu", name="fuse_ff1")(h_fused)
                f = layers.Dropout(0.1, name="fuse_drop")(f)
                h_fused = layers.Dense(d, name="fuse_ff2")(f)
            meta["used_cross_attn"] = True
        else:
            h_fused = layers.Concatenate(name="fuse_concat")([h_cnn_trim, h_gnn])
            d = int(h_fused.shape[-1] or 256)
            h_fused = layers.Dense(d, activation="relu", name="fuse_proj")(h_fused)

        meta["fused"] = True
        return h_fused, meta

    raise ValueError(f"Unknown model_type: {model_type}")
