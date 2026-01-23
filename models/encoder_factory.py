# models/encoder_factory.py
"""
Unified encoder input + trunk builder.

DROP-IN (updated 2026-01-19)

Why this update (your current bug symptom):
- You observed gnn / gnn_attn producing *identical* eval CSVs to cnn.
  The most common cause is silent config mismatch / fallback where the
  encoder path taken is not the one you think.

What this drop-in does:
1) **LAZY TF imports** (matches your repo’s new rule: importing modules should not
   initialize TF before setup_environment()).
2) **Robust variant resolution**:
   - uses config['model_type'] primarily
   - also considers config['encoder']['type'] if present
3) **Fail-fast guardrails**:
   - if model_type implies GNN but encoder.type implies CNN (or vice versa),
     raise unless encoder.allow_type_mismatch=True
   - if a GNN/hybrid variant is selected but adj_in is missing, raise
4) **One-line debug prints** (can be disabled):
   - prints the *actual branch* taken: cnn / gnn / cnn_gnn

Preserves:
- Your CNN 2D grid->seq backbone exactly (same math)
- Your GNN hooks: build_gnn_sequence_encoder + apply_local_attn
- Optional transformer helpers: add_local_attention / add_cross_modal_attention
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import tensorflow as tf


# --------------------------------
# Variant / config helpers
# --------------------------------
def _norm(s: Any) -> str:
    try:
        return str(s).strip().lower()
    except Exception:
        return ""


def _get_model_type(config: Dict[str, Any]) -> str:
    # Prefer explicit model_type; fall back to model.model_type if present.
    mt = _norm(config.get("model_type", ""))
    if mt:
        return mt
    m = config.get("model", {}) or {}
    return _norm(m.get("model_type", "")) or "vae"


def _get_encoder_type(config: Dict[str, Any]) -> str:
    enc = config.get("encoder", {}) or {}
    if isinstance(enc, dict):
        t = _norm(enc.get("type", ""))
        if t:
            return t
    # fallbacks (older configs)
    for k in ("encoder_type", "encoder_name"):
        t = _norm(config.get(k, ""))
        if t:
            return t
    return ""


def _resolve_variant(config: Dict[str, Any]) -> str:
    """
    Decide which encoder trunk to build.

    Primary driver: model_type.
    Secondary: encoder.type (used for consistency checks / mild fallback).
    """
    mt = _get_model_type(config)
    et = _get_encoder_type(config)

    # Canonicalize common aliases (optional)
    alias = {
        "cnn+gnn": "cnn_gnn",
        "cnn-gnn": "cnn_gnn",
        "hybrid": "cnn_gnn",
        "gnn+attn": "gnn_attn",
        "cnn+attn": "cnn_attn",
        "cnn_gnn+attn": "cnn_gnn_attn",
    }
    mt = alias.get(mt, mt)

    # Consistency guard: prevent silent mismatch
    enc_cfg = config.get("encoder", {}) or {}
    allow_mismatch = bool(enc_cfg.get("allow_type_mismatch", False))

    mt_is_gnnish = ("gnn" in mt)
    et_is_gnnish = ("gnn" in et)

    # If user explicitly declared encoder.type and it disagrees with model_type, fail-fast.
    if et and (mt_is_gnnish != et_is_gnnish) and (mt not in ("vae", "")):
        if not allow_mismatch:
            raise ValueError(
                f"Config mismatch: model_type='{mt}' but encoder.type='{et}'. "
                f"Set encoder.allow_type_mismatch=true to bypass (not recommended)."
            )

    # If model_type is missing/unknown but encoder.type is set, use encoder.type.
    if mt in ("", "vae") and et:
        return et

    return mt


def _debug_enabled(config: Dict[str, Any]) -> bool:
    dbg = config.get("debug", {}) or {}
    # default True: this is a high-value log for your current bug.
    return bool(dbg.get("print_encoder_factory", True))


# -------------------------
# 2D CNN backbone (grid -> seq)
# -------------------------
def _cnn_backbone_2d_seq(x_in, config: dict, name: str = "cnn2d"):
    """
    True 2D CNN over (time, bit) grid.

    Input:  (B, T, 32)
    Grid:   (B, T, 32, 1)
    Output: (B, T, D)  sequence features (time preserved)
    """
    # Lazy TF/Keras import
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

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
    T = int(x_in.shape[1]) if x_in.shape[1] is not None else int(config.get("receptive_field", 33))
    F = int(x_in.shape[2]) if x_in.shape[2] is not None else int(config.get("input_shape", [T, 32])[1])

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
    h_seq = layers.Lambda(lambda t: tf.reduce_mean(t, axis=2), name=f"{name}_mean_bits")(h)

    # Project to d_model for attention compatibility
    h_seq = layers.Dense(d_model, activation="relu", name=f"{name}_proj")(h_seq)
    h_seq = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_proj_ln")(h_seq)

    return h_seq  # (B,T,d_model)


# --------------------------------
# Inputs builder (named Inputs)
# --------------------------------
def build_encoder_inputs(config: dict) -> List[Any]:
    """
    Create Keras Inputs for the chosen variant.

    Returns:
      [x_in] for CNN-only
      [x_in, adj_in] for GNN / hybrid
    """
    # Lazy TF/Keras import
    from tensorflow import keras

    enc_cfg = (config.get("encoder", {}) or {})

    # Determine (T, F)
    if isinstance(enc_cfg, dict) and enc_cfg.get("input_shape") is not None:
        T, F = int(enc_cfg["input_shape"][0]), int(enc_cfg["input_shape"][1])
    elif isinstance(enc_cfg, dict) and enc_cfg.get("input_length") is not None:
        T, F = int(enc_cfg["input_length"]), int(enc_cfg.get("input_channels", 32) or 32)
    elif config.get("input_shape") is not None:
        T, F = int(config["input_shape"][0]), int(config["input_shape"][1])
    else:
        T, F = int(config.get("receptive_field", 33)), 32

    x_in = keras.Input(shape=(T, F), name="x_in")

    variant = _resolve_variant(config)
    if variant in ("cnn", "cnn_attn"):
        return [x_in]

    # GNN / hybrid needs adjacency
    gshape = None
    if isinstance(enc_cfg, dict):
        gshape = enc_cfg.get("gnn_input_shape", None)

    if gshape is None:
        wording = (config.get("gnn_wording", {}) or {})
        mode = _norm(wording.get("mode", "four_8bit_words"))
        V_default = 5 if mode == "sign_exp_frac_padded" else 4
        V = int((enc_cfg.get("V", V_default) if isinstance(enc_cfg, dict) else V_default))

        # Most of your pipeline uses (T-1) for adjacency timesteps.
        # If you ever switch adjacency to length T, update AdjacencyBuilder + this.
        gshape = (max(1, T - 1), V, V)

    adj_in = keras.Input(shape=tuple(gshape), name="adj_in")
    return [x_in, adj_in]


# --------------------------------
# Encoder builder (unified)
# --------------------------------
def build_encoder(config: dict, inputs: List[Any]) -> Tuple[Any, Dict[str, Any]]:
    """
    Build the encoder trunk and return (features, meta).

    features: (B, T, D) sequence features (time preserved)
    meta:     dict with lightweight details
    """
    # Lazy TF/Keras import
    from tensorflow.keras import layers

    variant = _resolve_variant(config)
    x_in = inputs[0]

    T_from_input = int(x_in.shape[1]) if x_in.shape[1] is not None else int(config.get("receptive_field", 33))
    if "receptive_field" not in config:
        config["receptive_field"] = T_from_input
    T = int(config["receptive_field"])

    meta: Dict[str, Any] = {
        "variant": variant,
        "timesteps": T,
        "encoder_type": _get_encoder_type(config) or None,
    }

    if _debug_enabled(config):
        in_sig = "x" if len(inputs) == 1 else "x+adj"
        print(f"[ENCODER_FACTORY] build_encoder: variant={variant} inputs={in_sig} T={T}")

    # ------------- CNN-only -------------
    if variant in ("cnn", "cnn_attn"):
        if len(inputs) != 1:
            raise ValueError(f"variant='{variant}' expects [x_in] only, got {len(inputs)} inputs.")

        h_cnn = _cnn_backbone_2d_seq(x_in, config, name="cnn2d")
        meta["cnn_d_model"] = int(h_cnn.shape[-1]) if h_cnn.shape[-1] is not None else None

        if variant == "cnn_attn":
            # Optional helper: transformer local attention
            try:
                from models.transformer_layers import add_local_attention as _add_local_attention
            except Exception:
                _add_local_attention = None

            if _add_local_attention is not None:
                attn_out = _add_local_attention(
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
                # Fallback: simple residual FF block (kept from your original)
                d = int(h_cnn.shape[-1] or 128)
                f = layers.Dense(2 * d, activation="relu", name="cnn_attn_ff1")(h_cnn)
                f = layers.Dropout(float(config.get("attn_dropout", 0.1)), name="cnn_attn_drop")(f)
                f = layers.Dense(d, name="cnn_attn_ff2")(f)
                h_cnn = layers.LayerNormalization(epsilon=1e-5, name="cnn_attn_ln")(h_cnn + f)

            meta["used_attn"] = True

        return h_cnn, meta  # (B, T, D)

    # ------------- GNN-only -------------
    if variant in ("gnn", "gnn_attn"):
        if len(inputs) != 2:
            raise ValueError(f"variant='{variant}' requires [x_in, adj_in], got {len(inputs)} inputs.")
        adj_in = inputs[1]

        # Lazy import to avoid TF side effects at module import time
        from models.gnn import build_gnn_sequence_encoder as _build_gnn_sequence_encoder
        from models.gnn import apply_local_attn as _apply_local_attn

        h_seq = _build_gnn_sequence_encoder(config, x_in, adj_in, return_sequence=True)

        if variant == "gnn_attn":
            h_seq = _apply_local_attn(h_seq, config)
            meta["used_attn"] = True

        meta["gnn_seq"] = True
        return h_seq, meta

    # ------------- CNN + GNN (fusion) -------------
    if variant in ("cnn_gnn", "cnn_gnn_attn"):
        if len(inputs) != 2:
            raise ValueError(f"variant='{variant}' requires [x_in, adj_in], got {len(inputs)} inputs.")
        adj_in = inputs[1]

        from models.gnn import build_gnn_sequence_encoder as _build_gnn_sequence_encoder

        h_cnn = _cnn_backbone_2d_seq(x_in, config, name="cnn2d")
        h_gnn = _build_gnn_sequence_encoder(config, x_in, adj_in, return_sequence=True)

        # Your original: GNN often uses T-1; trim CNN to match
        h_cnn_trim = layers.Lambda(lambda t: t[:, :-1, :], name="cnn_trim_to_Tm1")(h_cnn)

        if variant == "cnn_gnn_attn":
            try:
                from models.transformer_layers import add_cross_modal_attention as _add_cross_modal_attention
            except Exception:
                _add_cross_modal_attention = None

            if _add_cross_modal_attention is not None:
                h_fused = _add_cross_modal_attention(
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

    raise ValueError(f"Unknown/unsupported variant='{variant}' (from model_type/encoder.type).")
