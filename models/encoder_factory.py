# models/encoder_factory.py
"""
Unified encoder input + trunk builder.

DROP-IN (updated 2026-02-07)

Fixes / Adds:
- Treats model_type='vae' as overall model class, NOT encoder variant -> defaults to 'cnn'
- Adds explicit support for XCA encoder variants (x-only, no adjacency)
- Adds native support for TEMPORAL variants (e.g., encoder.type='temporal_gnn_bit32') WITHOUT requiring models.temporal_gnn
  - Temporal encoder uses masked self-attention as message passing over timesteps-as-nodes
  - Builds edge mask from encoder.temporal_graph.{topology,dilations,window_radius}
  - Optional rel_time_encoding (mode='rel_dt'): adds learned relative-position features
- Prevents silent fallback: if encoder.type is set, it becomes the encoder variant
- Maintains lazy TF imports (no TF side-effects at module import time)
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


def _is_xca_variant(v: str) -> bool:
    v = _norm(v)
    # Keep this permissive: any encoder.type starting with "xca" counts.
    return v.startswith("xca")


def _is_temporal_variant(v: str) -> bool:
    v = _norm(v)
    # Match the sweep's key and any temporal* family names.
    if v in ("temporal_gnn_bit32", "temporal_gnn", "temporal32_gnn", "temporal_bit32"):
        return True
    return v.startswith("temporal")


def _resolve_variant(config: Dict[str, Any]) -> str:
    """
    Decide which encoder trunk to build.

    IMPORTANT:
    - model_type='vae' describes the overall model class, not the encoder choice.
    - encoder.type, when set, explicitly selects the encoder variant.
    """
    mt = _get_model_type(config)
    et = _get_encoder_type(config)

    alias = {
        "cnn+gnn": "cnn_gnn",
        "cnn-gnn": "cnn_gnn",
        "hybrid": "cnn_gnn",
        "gnn+attn": "gnn_attn",
        "cnn+attn": "cnn_attn",
        "cnn_gnn+attn": "cnn_gnn_attn",
    }
    mt = alias.get(mt, mt)

    # If encoder.type is explicitly set, it wins (this is how sweeps should control encoders).
    if et:
        return et

    # model_type='vae' is NOT an encoder; default to CNN encoder unless overridden.
    if mt in ("", "vae"):
        return "cnn"

    return mt


def _debug_enabled(config: Dict[str, Any]) -> bool:
    dbg = config.get("debug", {}) or {}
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
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    d_model = int(config.get("cnn_d_model", 128))
    dropout = float(config.get("cnn_dropout", 0.1))

    l2v = float(config.get("cnn_l2", 1e-4))
    l2 = regularizers.l2(l2v) if l2v and l2v > 0 else None

    k_time1 = int(config.get("cnn_time_k1", 5))
    k_time2 = int(config.get("cnn_time_k2", 5))
    dil2 = int(config.get("cnn_time_dilation2", 2))
    k_bit = int(config.get("cnn_bit_k", 3))
    k_sq = int(config.get("cnn_square_k", 3))

    f_time = int(config.get("cnn_stem_filters_time", 32))
    f_bit = int(config.get("cnn_stem_filters_bit", 16))
    f_sq = int(config.get("cnn_stem_filters_square", 32))
    f_fuse = int(config.get("cnn_fuse_filters", 64))

    T = int(x_in.shape[1]) if x_in.shape[1] is not None else int(config.get("receptive_field", 33))
    F = int(x_in.shape[2]) if x_in.shape[2] is not None else int(config.get("input_shape", [T, 32])[1])

    x = layers.Reshape((T, F, 1), name=f"{name}_to_hw1")(x_in)

    b_time = layers.Conv2D(
        f_time, (k_time1, 1), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_time{k_time1}"
    )(x)

    b_time_dil = layers.Conv2D(
        f_time, (k_time2, 1), padding="same", activation="relu",
        dilation_rate=(dil2, 1), kernel_regularizer=l2, name=f"{name}_time{k_time2}_dil{dil2}"
    )(x)

    b_bit = layers.Conv2D(
        f_bit, (1, k_bit), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_bit{k_bit}"
    )(x)

    b_sq = layers.Conv2D(
        f_sq, (k_sq, k_sq), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_sq{k_sq}"
    )(x)

    h = layers.Concatenate(name=f"{name}_stem_concat")([b_time, b_time_dil, b_bit, b_sq])
    h = layers.Dropout(dropout, name=f"{name}_stem_drop")(h)
    h = layers.Conv2D(
        f_fuse, (1, 1), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_stem_fuse"
    )(h)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_stem_ln")(h)

    h = layers.Conv2D(
        f_fuse, (3, 3), padding="same", activation="relu",
        kernel_regularizer=l2, name=f"{name}_deepen"
    )(h)
    h = layers.Dropout(dropout, name=f"{name}_post_drop")(h)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_post_ln")(h)

    h_seq = layers.Lambda(lambda t: tf.reduce_mean(t, axis=2), name=f"{name}_mean_bits")(h)

    h_seq = layers.Dense(d_model, activation="relu", name=f"{name}_proj")(h_seq)
    h_seq = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_proj_ln")(h_seq)

    return h_seq


# --------------------------------
# Temporal encoder (timesteps-as-nodes)
# --------------------------------
def _build_temporal_mask(T: int, tg: Dict[str, Any]) -> "tf.Tensor":
    import tensorflow as tf

    topo = _norm(tg.get("topology", "chain"))
    dilations = tg.get("dilations", [1])
    try:
        dilations = [int(x) for x in (dilations or [1])]
    except Exception:
        dilations = [1]

    window_radius = int(tg.get("window_radius", max(1, T // 2)))
    center = int(tg.get("center_index", T // 2))

    # Build boolean adjacency (T,T)
    mask = [[False] * T for _ in range(T)]

    def _add_edge(i: int, j: int) -> None:
        if 0 <= i < T and 0 <= j < T:
            mask[i][j] = True

    # Always allow self
    for i in range(T):
        _add_edge(i, i)

    if topo == "chain":
        for i in range(T):
            _add_edge(i, i - 1)
            _add_edge(i, i + 1)

    elif topo == "chain_dilated":
        ds = dilations if dilations else [1]
        for i in range(T):
            for d in ds:
                _add_edge(i, i - d)
                _add_edge(i, i + d)

    elif topo == "window_to_center":
        # Connect nodes within radius to the center node (both directions)
        r = max(0, int(window_radius))
        lo = max(0, center - r)
        hi = min(T - 1, center + r)
        for i in range(lo, hi + 1):
            _add_edge(i, center)
            _add_edge(center, i)

    else:
        # Unknown topology -> fall back to chain
        for i in range(T):
            _add_edge(i, i - 1)
            _add_edge(i, i + 1)

    # Convert to (1,T,T) boolean tensor
    return tf.constant([mask], dtype=tf.bool)


def _temporal_rel_time_features(T: int, tg: Dict[str, Any], *, out_dim: int) -> "tf.Tensor":
    """
    Returns (1,T,out_dim) learned features from relative position to center.
    """
    import tensorflow as tf

    center = int(tg.get("center_index", T // 2))
    # rel positions: [-center, ..., T-1-center]
    rel = tf.cast(tf.range(T) - center, tf.float32)  # (T,)
    # normalize for stability
    rel = rel / tf.maximum(1.0, tf.cast(T, tf.float32))
    rel = tf.reshape(rel, (1, T, 1))  # (1,T,1)

    # Small MLP-ish projection: Dense(out_dim, relu) then Dense(out_dim)
    # NOTE: we build these as ops via tf.keras.layers on the fly in the main function
    return rel  # raw, projected later


def _build_temporal_gnn_sequence_encoder(config: Dict[str, Any], x_in) -> Any:
    """
    Temporal message passing using masked self-attention.

    Input:  x_in (B,T,F)
    Output: h_seq (B,T,D)
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    enc = (config.get("encoder", {}) or {})
    tg = (enc.get("temporal_graph", {}) or {}) if isinstance(enc, dict) else {}
    if not isinstance(tg, dict):
        tg = {}

    T = int(x_in.shape[1]) if x_in.shape[1] is not None else int(config.get("receptive_field", 33))
    F = int(x_in.shape[2]) if x_in.shape[2] is not None else 32

    # Model dims (defaults chosen to be safe)
    d_model = int(tg.get("d_model", enc.get("d_model", config.get("d_model", 128)) if isinstance(enc, dict) else config.get("d_model", 128)))
    num_layers = int(tg.get("num_layers", 2))
    num_heads = int(tg.get("num_heads", 4))
    dropout = float(tg.get("dropout", config.get("attn_dropout", 0.1)))

    # Feedforward size
    ff_dim = int(tg.get("ff_dim", max(2 * d_model, 128)))

    # Build constant adjacency mask (1,T,T)
    attn_mask_const = _build_temporal_mask(T, tg)

    # Projection to model dim
    h = layers.Dense(d_model, activation=None, name="temporal_in_proj")(x_in)
    h = layers.LayerNormalization(epsilon=1e-5, name="temporal_in_ln")(h)

    # Optional rel-time encoding
    rte = tg.get("rel_time_encoding", {}) if isinstance(tg.get("rel_time_encoding", {}), dict) else {}
    rte_enabled = bool(rte.get("enabled", False))
    rte_mode = _norm(rte.get("mode", ""))
    rte_dim = int(rte.get("dim", 16))
    rte_drop = float(rte.get("dropout", 0.0))

    if rte_enabled and (rte_mode in ("rel_dt", "reldt", "rel")):
        raw_rel = _temporal_rel_time_features(T, tg, out_dim=rte_dim)  # (1,T,1)
        # Project rel -> (1,T,rte_dim), then broadcast to batch at runtime
        rel_proj1 = layers.Dense(rte_dim, activation="relu", name="temporal_rel_proj1")
        rel_proj2 = layers.Dense(rte_dim, activation=None, name="temporal_rel_proj2")
        rel_feat_1 = rel_proj2(rel_proj1(raw_rel))  # (1,T,rte_dim)

        def _tile_rel(z):
            b = tf.shape(z)[0]
            return tf.tile(rel_feat_1, [b, 1, 1])

        rel_feat = layers.Lambda(_tile_rel, name="temporal_rel_tile")(h)  # uses h only for batch
        if rte_drop and rte_drop > 0:
            rel_feat = layers.Dropout(rte_drop, name="temporal_rel_drop")(rel_feat)

        # Concatenate and project back to d_model
        h = layers.Concatenate(name="temporal_rel_concat")([h, rel_feat])
        h = layers.Dense(d_model, activation="relu", name="temporal_rel_fuse")(h)
        h = layers.LayerNormalization(epsilon=1e-5, name="temporal_rel_fuse_ln")(h)

    # Attention stack
    key_dim = max(1, d_model // max(1, num_heads))

    def _tile_mask(z):
        b = tf.shape(z)[0]
        return tf.tile(attn_mask_const, [b, 1, 1])  # (B,T,T)

    for li in range(max(1, num_layers)):
        mask_b = layers.Lambda(_tile_mask, name=f"temporal_mask_tile_{li}")(h)

        mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout,
            name=f"temporal_mha_{li}",
        )
        attn_out = mha(query=h, value=h, key=h, attention_mask=mask_b)

        attn_out = layers.Dropout(dropout, name=f"temporal_attn_drop_{li}")(attn_out)
        h = layers.LayerNormalization(epsilon=1e-5, name=f"temporal_attn_ln_{li}")(h + attn_out)

        ff = layers.Dense(ff_dim, activation="relu", name=f"temporal_ff1_{li}")(h)
        ff = layers.Dropout(dropout, name=f"temporal_ff_drop_{li}")(ff)
        ff = layers.Dense(d_model, activation=None, name=f"temporal_ff2_{li}")(ff)
        h = layers.LayerNormalization(epsilon=1e-5, name=f"temporal_ff_ln_{li}")(h + ff)

    return h


# --------------------------------
# Inputs builder (named Inputs)
# --------------------------------
def build_encoder_inputs(config: dict) -> List[Any]:
    """
    Create Keras Inputs for the chosen variant.

    Returns:
      [x_in] for CNN-only / XCA / TEMPORAL
      [x_in, adj_in] for GNN / hybrid
    """
    from tensorflow import keras

    enc_cfg = (config.get("encoder", {}) or {})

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

    # XCA is x-only (no adjacency)
    if _is_xca_variant(variant):
        return [x_in]

    # TEMPORAL is also x-only (builds topology internally)
    if _is_temporal_variant(variant):
        return [x_in]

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

    # ------------- TEMPORAL -------------
    if _is_temporal_variant(variant):
        if len(inputs) != 1:
            raise ValueError(f"variant='{variant}' expects [x_in] only, got {len(inputs)} inputs.")
        h_seq = _build_temporal_gnn_sequence_encoder(config, x_in)
        meta["temporal_seq"] = True
        return h_seq, meta

    # ------------- XCA -------------
    if _is_xca_variant(variant):
        if len(inputs) != 1:
            raise ValueError(f"variant='{variant}' expects [x_in] only, got {len(inputs)} inputs.")

        try:
            from models.xca import build_xca_sequence_encoder as _build_xca_sequence_encoder
        except Exception as e:
            raise ImportError(
                "XCA variant selected but models.xca.build_xca_sequence_encoder is not available. "
                "Add it or update encoder_factory imports to your actual XCA builder."
            ) from e

        h_seq = _build_xca_sequence_encoder(config, x_in, variant=variant)
        meta["xca_seq"] = True
        return h_seq, meta

    # ------------- CNN-only -------------
    if variant in ("cnn", "cnn_attn"):
        if len(inputs) != 1:
            raise ValueError(f"variant='{variant}' expects [x_in] only, got {len(inputs)} inputs.")

        h_cnn = _cnn_backbone_2d_seq(x_in, config, name="cnn2d")
        meta["cnn_d_model"] = int(h_cnn.shape[-1]) if h_cnn.shape[-1] is not None else None

        if variant == "cnn_attn":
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
                d = int(h_cnn.shape[-1] or 128)
                f = layers.Dense(2 * d, activation="relu", name="cnn_attn_ff1")(h_cnn)
                f = layers.Dropout(float(config.get("attn_dropout", 0.1)), name="cnn_attn_drop")(f)
                f = layers.Dense(d, name="cnn_attn_ff2")(f)
                h_cnn = layers.LayerNormalization(epsilon=1e-5, name="cnn_attn_ln")(h_cnn + f)

            meta["used_attn"] = True

        return h_cnn, meta

    # ------------- GNN-only -------------
    if variant in ("gnn", "gnn_attn"):
        if len(inputs) != 2:
            raise ValueError(f"variant='{variant}' requires [x_in, adj_in], got {len(inputs)} inputs.")
        adj_in = inputs[1]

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
