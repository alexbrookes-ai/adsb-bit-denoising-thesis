# models/encoder_factory.py
from __future__ import annotations
from typing import List, Tuple, Dict, Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Optional helpers if you added them earlier
try:
    from models.transformer_layers import add_cross_modal_attention, add_local_attention
except Exception:
    add_cross_modal_attention = None
    add_local_attention = None

from models.gnn import build_gnn_sequence_encoder, apply_local_attn


# -------------------------
# Small CNN backbone (seq)
# -------------------------
def _cnn_backbone_seq(x_in: tf.Tensor, config: dict, name: str = "cnn") -> tf.Tensor:
    """
    Build a lightweight temporal CNN that preserves length (B, T, 32) -> (B, T, D).
    """
    d_model = int(config.get("cnn_d_model", 128))
    dropout = float(config.get("cnn_dropout", 0.1))

    h = layers.Conv1D(d_model, 5, padding="same", activation="relu", name=f"{name}_conv1")(x_in)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(h)
    h = layers.Conv1D(d_model, 3, padding="same", activation="relu", name=f"{name}_conv2")(h)
    h = layers.Dropout(dropout, name=f"{name}_drop")(h)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(h)
    return h  # (B, T, d_model)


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
    # Resolve T, F from input_shape, fallback to receptive_field
    enc_cfg = (config.get("encoder", {}) or {})

    # Prefer encoder overrides (AoO sets these)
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
    # Try to use encoder.gnn_input_shape if present (set by runner after probing adjacency)
    enc_cfg = (config.get("encoder", {}) or {})
    gshape = enc_cfg.get("gnn_input_shape")
    if gshape is None:
        # Fallback: (T-1, V, V) with a safe default for V
        gshape = enc_cfg.get("gnn_input_shape")
        if gshape is None:
            # Fallback: infer V from bit-wording mode (default 4x8 words)
            wording = (config.get("gnn_wording", {}) or {})
            mode = str(wording.get("mode", "four_8bit_words")).lower().strip()

            if mode == "sign_exp_frac_padded":
                V_default = 5
            else:
                V_default = 4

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
    meta:     dict with lightweight details (e.g., channels, used_attention)
    """
    model_type = str(config["model_type"])
    x_in = inputs[0]

    # Derive/record receptive_field defensively to satisfy downstream GNN code
    T_from_input = int(x_in.shape[1]) if x_in.shape[1] is not None else int(config.get("receptive_field", 33))
    if "receptive_field" not in config:
        config["receptive_field"] = T_from_input
    T = int(config["receptive_field"])

    meta: Dict[str, Any] = {"type": model_type, "timesteps": T}

    # ------------- CNN-only -------------
    if model_type in ("cnn", "cnn_attn"):
        h_cnn = _cnn_backbone_seq(x_in, config, name="cnn")
        meta["cnn_d_model"] = int(h_cnn.shape[-1]) if h_cnn.shape[-1] is not None else None

        # Optional local attention on the CNN stream
        if model_type == "cnn_attn":
            if add_local_attention is not None:
                h_cnn = add_local_attention(
                    h_cnn,
                    num_heads=int(config.get("attn_num_heads", 4)),
                    d_model=int(config.get("attn_d_model", int(h_cnn.shape[-1] or 128))),
                    ff_dim=int(config.get("attn_ff_dim", 2 * int(h_cnn.shape[-1] or 128))),
                    dropout=float(config.get("attn_dropout", 0.1)),
                    name="cnn_local_attn",
                )
            else:
                # Fallback: simple residual MLP
                d = int(h_cnn.shape[-1] or 128)
                f = layers.Dense(2 * d, activation="relu", name="cnn_attn_ff1")(h_cnn)
                f = layers.Dropout(0.1, name="cnn_attn_drop")(f)
                f = layers.Dense(d, name="cnn_attn_ff2")(f)
                h_cnn = layers.LayerNormalization(epsilon=1e-5, name="cnn_attn_ln")(h_cnn + f)
            meta["used_attn"] = True

        return h_cnn, meta  # (B, T, D)

    # ------------- GNN-only -------------
    if model_type in ("gnn", "gnn_attn"):
        assert len(inputs) == 2, "GNN variants require [x_in, adj_in]"
        adj_in = inputs[1]

        # Build sequence features from GNN (B, T-1, D)
        h_seq = build_gnn_sequence_encoder(config, x_in, adj_in, return_sequence=True)

        # For gnn_attn, apply local temporal attention
        if model_type == "gnn_attn":
            h_seq = apply_local_attn(h_seq, config)  # returns (B,T-1,D) or (B,D) if T-1==1
            meta["used_attn"] = True

        meta["gnn_seq"] = True
        return h_seq, meta

    # ------------- CNN + GNN (fusion) -------------
    if model_type in ("cnn_gnn", "cnn_gnn_attn"):
        assert len(inputs) == 2, "Hybrid variants require [x_in, adj_in]"
        adj_in = inputs[1]

        # CNN stream (B, T, Dc)
        h_cnn = _cnn_backbone_seq(x_in, config, name="cnn")
        # GNN stream (B, T-1, Dg)
        h_gnn = build_gnn_sequence_encoder(config, x_in, adj_in, return_sequence=True)

        # Align timelines: trim CNN to T-1 to match GNN
        h_cnn_trim = layers.Lambda(lambda t: t[:, :-1, :], name="cnn_trim_to_Tm1")(h_cnn)

        if model_type == "cnn_gnn_attn":
            # Cross-modal attention if available; otherwise concat + MLP
            if add_cross_modal_attention is not None:
                h_fused = add_cross_modal_attention(
                    h_cnn_trim, h_gnn,
                    num_heads=int(config.get("attn_num_heads", 4)),
                    d_model=int(config.get("attn_d_model", 256)),
                    ff_dim=int(config.get("attn_ff_dim", 512)),
                    dropout=float(config.get("attn_dropout", 0.1)),
                    name="xattn"
                )
            else:
                h_fused = layers.Concatenate(name="fuse_concat")([h_cnn_trim, h_gnn])
                d = int(h_fused.shape[-1] or 256)
                f = layers.Dense(d, activation="relu", name="fuse_ff1")(h_fused)
                f = layers.Dropout(0.1, name="fuse_drop")(f)
                h_fused = layers.Dense(d, name="fuse_ff2")(f)
            meta["used_cross_attn"] = True
        else:
            # Simple concatenation + linear projection
            h_fused = layers.Concatenate(name="fuse_concat")([h_cnn_trim, h_gnn])
            d = int(h_fused.shape[-1] or 256)
            h_fused = layers.Dense(d, activation="relu", name="fuse_proj")(h_fused)

        meta["fused"] = True
        return h_fused, meta

    raise ValueError(f"Unknown model_type: {model_type}")

