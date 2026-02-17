#!/usr/bin/env python3
"""
encoder_factory.py
----------------------------------------------------------------------
Unified encoder input + trunk builder.

DROP-IN (updated 2026-02-17, rev E)

REV E FIXES (critical, for your crash):
- Fix rel_time_encoding broadcast bug:
    h is (B,T,D) but embedding was (T,D) -> Add() fails.
  We now expand embedding to (1,T,D) so it broadcasts over batch.

Keeps REV D fixes:
- Keras 3 compatibility: no tf.keras.backend.learning_phase()
- TemporalMaskTileDropout uses training flag when provided, else defaults False
- Supports both python-bool and Tensor training predicates
- Adds compute_output_shape() for better shape inference
- temporal d_model prefers encoder.d_model / encoder.hidden before top-level d_model

All other behavior unchanged from rev D.
----------------------------------------------------------------------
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
        n = _norm(enc.get("name", ""))
        if n:
            return n
    for k in ("encoder_type", "encoder_name"):
        t = _norm(config.get(k, ""))
        if t:
            return t
    return ""


def _is_xca_variant(v: str) -> bool:
    return _norm(v).startswith("xca")


def _is_temporal_variant(v: str) -> bool:
    v = _norm(v)
    if v in ("temporal_gnn_bit32", "temporal_gnn", "temporal32_gnn", "temporal_bit32"):
        return True
    return v.startswith("temporal")


def _resolve_variant(config: Dict[str, Any]) -> str:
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

    if et:
        return et
    if mt in ("", "vae"):
        return "cnn"
    return mt


def _debug_enabled(config: Dict[str, Any]) -> bool:
    dbg = config.get("debug", {}) or {}
    return bool(dbg.get("print_encoder_factory", True))


def _get_TF_from_shape(shape_val: Any) -> Optional[Tuple[int, int]]:
    """
    Parse [T,F] from various config shape hints.
    Returns (T,F) if parseable.
    """
    try:
        if isinstance(shape_val, (list, tuple)) and len(shape_val) >= 2:
            T = int(shape_val[0])
            F = int(shape_val[1])
            if T > 0 and F > 0:
                return (T, F)
    except Exception:
        pass
    return None


def _resolve_input_TF(config: Dict[str, Any]) -> Tuple[int, int]:
    """
    Robustly resolve (T,F) from config mirrors.
    Preference order:
      encoder.input_shape -> input_shape -> receptive_field -> data.receptive_field -> default (33,32)
    """
    T, F, _src = _resolve_input_TF_with_source(config)
    return (T, F)


def _resolve_input_TF_with_source(config: Dict[str, Any]) -> Tuple[int, int, str]:
    """
    Like _resolve_input_TF but returns (T, F, source_key) so we can print
    where the shape came from.
    Preference order:
      encoder.input_shape -> input_shape -> receptive_field/aliases -> data.receptive_field/aliases -> default
    """
    T_default, F_default = 33, 32

    enc = config.get("encoder", {}) or {}
    if isinstance(enc, dict):
        tf_pair = _get_TF_from_shape(enc.get("input_shape", None))
        if tf_pair is not None:
            return tf_pair[0], tf_pair[1], "encoder.input_shape"

    tf_pair = _get_TF_from_shape(config.get("input_shape", None))
    if tf_pair is not None:
        return tf_pair[0], tf_pair[1], "input_shape"

    for key in ("receptive_field", "T", "seq_len", "window_len", "window_size"):
        try:
            v = config.get(key, None)
            if v is not None:
                T = int(v)
                if T > 0:
                    return T, F_default, key
        except Exception:
            pass

    data = config.get("data", {}) or {}
    if isinstance(data, dict):
        for key in ("receptive_field", "T", "seq_len", "window_len", "window_size"):
            try:
                v = data.get(key, None)
                if v is not None:
                    T = int(v)
                    if T > 0:
                        return T, F_default, f"data.{key}"
            except Exception:
                pass

    return T_default, F_default, "default(33,32)"


def _get_base_config_paths(config: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """
    Best-effort: if the runner injected base/override paths into merged config,
    print them. Otherwise returns (None, None).

    Recommended runner keys:
      config["_base_config_path"]  = <yaml path>
      config["_override_path"]     = <override json path>

    Common aliases are also checked.
    """
    base_keys = ("_base_config_path", "base_config_path", "base_yaml", "_base_yaml")
    ovr_keys = ("_override_path", "override_path", "override_json", "_override_json")
    base = None
    ovr = None
    for k in base_keys:
        v = config.get(k, None)
        if v:
            base = str(v)
            break
    for k in ovr_keys:
        v = config.get(k, None)
        if v:
            ovr = str(v)
            break
    return base, ovr


def _summarize_encoder_spec(config: Dict[str, Any], *, resolved_variant: str, adjacency_enabled: bool) -> str:
    """
    Returns a compact multi-line string describing the encoder specs that
    encoder_factory will use.
    """
    mt = _get_model_type(config)
    enc = config.get("encoder", {}) or {}
    et = _get_encoder_type(config)

    T, F, tf_src = _resolve_input_TF_with_source(config)
    base_yaml, override_path = _get_base_config_paths(config)

    # Temporal knobs (if any)
    tg: Dict[str, Any] = {}
    if isinstance(enc, dict):
        tg = enc.get("temporal_graph", {}) or {}
        if not isinstance(tg, dict):
            tg = {}

    topo = _norm(tg.get("topology", "")) or "chain"
    dils = tg.get("dilations", None)
    depth = tg.get("depth", None)
    num_heads = tg.get("num_heads", None)
    drop = tg.get("dropout", None)
    ffn_mult = tg.get("ffn_mult", None)
    mask_drop = tg.get("mask_dropout", None)
    center = tg.get("center_index", None)
    win_r = tg.get("window_radius", None)

    r = tg.get("rel_time_encoding", {}) or {}
    if not isinstance(r, dict):
        r = {}
    r_enabled = bool(r.get("enabled", False))
    r_dim = r.get("dim", None)
    r_drop = r.get("dropout", None)

    # Optional readout knobs (if present)
    readout = _norm(enc.get("readout", "")) if isinstance(enc, dict) else ""
    ra = enc.get("readout_attn", {}) if isinstance(enc, dict) else {}
    if not isinstance(ra, dict):
        ra = {}
    ra_dim = ra.get("attn_dim", None)
    ra_drop = ra.get("dropout", None)

    lines: List[str] = []
    lines.append("[ENCODER_FACTORY][CONFIG] ----------------------------------------")
    if base_yaml or override_path:
        lines.append(f"[ENCODER_FACTORY][CONFIG] base_yaml={base_yaml}  override={override_path}")
    lines.append(
        f"[ENCODER_FACTORY][CONFIG] model_type={mt}  encoder_type/name={et}  resolved_variant={resolved_variant}"
    )
    lines.append(f"[ENCODER_FACTORY][CONFIG] input(T,F)=({T},{F})  source={tf_src}")
    lines.append(f"[ENCODER_FACTORY][CONFIG] adjacency_enabled={bool(adjacency_enabled)}")
    if _is_temporal_variant(resolved_variant):
        lines.append("[ENCODER_FACTORY][CONFIG] temporal_graph:")
        lines.append(f"  topology={topo}  dilations={dils}  depth={depth}  num_heads={num_heads}")
        lines.append(f"  dropout={drop}  ffn_mult={ffn_mult}  mask_dropout={mask_drop}")
        lines.append(f"  center_index={center}  window_radius={win_r}")
        lines.append(f"  rel_time_encoding: enabled={r_enabled}  dim={r_dim}  dropout={r_drop}")
    if readout:
        lines.append(
            f"[ENCODER_FACTORY][CONFIG] readout={readout}  readout_attn.attn_dim={ra_dim}  readout_attn.dropout={ra_drop}"
        )
    lines.append("[ENCODER_FACTORY][CONFIG] ----------------------------------------")
    return "\n".join(lines)


# -------------------------
# 2D CNN backbone
# -------------------------
def _cnn_backbone_2d_seq(x_in, config: dict, name: str = "cnn2d"):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    d_model = int(config.get("cnn_d_model", 128))
    dropout = float(config.get("cnn_dropout", 0.1))
    l2v = float(config.get("cnn_l2", 1e-4))
    l2 = regularizers.l2(l2v) if l2v > 0 else None

    T = int(x_in.shape[1]) if x_in.shape[1] is not None else _resolve_input_TF(config)[0]
    F = int(x_in.shape[2]) if x_in.shape[2] is not None else _resolve_input_TF(config)[1]

    x = layers.Reshape((T, F, 1), name=f"{name}_to_hw1")(x_in)

    # Multi-scale temporal/spectral branches
    b_time = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2)(x)
    b_bit = layers.Conv2D(16, (1, 3), padding="same", activation="relu", kernel_regularizer=l2)(x)

    h = layers.Concatenate()([b_time, b_bit])
    h = layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2)(h)
    h = layers.LayerNormalization()(h)
    h = layers.Dropout(dropout)(h)

    # Reduce bits dimension via mean pooling to get sequence
    h_seq = layers.Lambda(lambda t: tf.reduce_mean(t, axis=2), name=f"{name}_mean_bits")(h)
    h_seq = layers.Dense(d_model, activation="relu")(h_seq)
    return h_seq


# -------------------------
# Temporal mask + helpers
# -------------------------
def _build_temporal_mask(T: int, tg: Dict[str, Any]) -> "tf.Tensor":
    """
    Returns a boolean mask of shape (1, T, T) where mask[q,k]=True means
    query timestep q may attend to key timestep k.

    Supports:
      - topology: chain | chain_dilated | window_to_center
      - dilations: list[int] used for chain_dilated
      - center_index: int (default (T-1)//2)
      - window_radius: int (default (T-1)//2)
    """
    import tensorflow as tf

    tg = tg or {}
    topo = _norm(tg.get("topology", "chain"))

    # defaults
    center = tg.get("center_index", None)
    try:
        center = int(center) if center is not None else (T - 1) // 2
    except Exception:
        center = (T - 1) // 2
    center = max(0, min(T - 1, center))

    window_radius = tg.get("window_radius", None)
    try:
        window_radius = int(window_radius) if window_radius is not None else (T - 1) // 2
    except Exception:
        window_radius = (T - 1) // 2
    window_radius = max(0, min(T - 1, window_radius))

    dilations = tg.get("dilations", [1])
    try:
        dilations = [int(d) for d in (dilations or []) if int(d) > 0]
    except Exception:
        dilations = [1]
    if not dilations:
        dilations = [1]

    # Initialize: allow self always
    mask = [[False] * T for _ in range(T)]
    for i in range(T):
        mask[i][i] = True

    if topo in ("chain", "sequential_chain"):
        for i in range(T):
            if i > 0:
                mask[i][i - 1] = True
            if i < T - 1:
                mask[i][i + 1] = True

    elif topo in ("chain_dilated", "dilated_chain", "chain-dilated"):
        for i in range(T):
            for d in dilations:
                j = i - d
                k = i + d
                if 0 <= j < T:
                    mask[i][j] = True
                if 0 <= k < T:
                    mask[i][k] = True

    elif topo in ("window_to_center", "window-center", "center_window"):
        lo = max(0, center - window_radius)
        hi = min(T - 1, center + window_radius)
        # Center attends to all nodes in window in one hop
        for t in range(lo, hi + 1):
            mask[center][t] = True

    else:
        # fallback to chain
        for i in range(T):
            if i > 0:
                mask[i][i - 1] = True
            if i < T - 1:
                mask[i][i + 1] = True

    return tf.constant([mask], dtype=tf.bool)


def _make_temporal_mask_tile_dropout_layer(attn_mask_bool, T: int, mask_dropout: float):
    """
    Returns a small Keras Layer that:
      - tiles (1,T,T) -> (B,T,T)
      - converts to float mask
      - applies mask dropout during training (preserves diagonal)
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    mask_dropout = float(mask_dropout)
    mask_dropout = max(0.0, min(0.95, mask_dropout))

    class TemporalMaskTileDropout(layers.Layer):
        def __init__(self):
            super().__init__(name="temporal_mask_tile_dropout")
            # store as constant tensor (1,T,T) bool
            self._mask = tf.cast(attn_mask_bool, tf.bool)

        def compute_output_shape(self, input_shape):
            # input: (B,T,D) or (None,T,D) -> output: (B,T,T)
            b = input_shape[0]
            return (b, T, T)

        def call(self, h, training=None):
            # tile to (B,T,T)
            b = tf.shape(h)[0]
            m = tf.tile(self._mask, [b, 1, 1])  # bool
            m = tf.cast(m, tf.float32)          # float mask for MHA

            if mask_dropout <= 0.0:
                return m

            # Keras 3: learning_phase() removed. Rely on `training` when provided.
            # Fallback to inference if unknown.
            if training is None:
                training = False

            def _apply_drop():
                keep = tf.cast(tf.random.uniform(tf.shape(m)) >= mask_dropout, tf.float32)
                diag = tf.eye(T, batch_shape=[b], dtype=tf.float32)
                keep = tf.maximum(keep, diag)  # preserve diagonal
                return m * keep

            # Handle both tensor and python-bool `training`
            if tf.is_tensor(training):
                return tf.cond(tf.cast(training, tf.bool), _apply_drop, lambda: m)
            return _apply_drop() if bool(training) else m

    return TemporalMaskTileDropout()


def _apply_rel_time_encoding(h, *, T: int, tg: Dict[str, Any], name_prefix: str = "rel_time"):
    """
    Learned relative-time encoding added to h.
    Uses indices (t - center) shifted to [0, 2*T-2].

    REV E FIX:
      - emb is (T,D); h is (B,T,D)
      - expand emb -> (1,T,D) so Add broadcasts over batch.
    """
    from tensorflow.keras import layers
    import tensorflow as tf

    r = (tg or {}).get("rel_time_encoding", {}) or {}
    if not isinstance(r, dict):
        return h

    enabled = bool(r.get("enabled", False))
    if not enabled:
        return h

    dim = int(r.get("dim", 16))
    dim = max(1, dim)
    drop = float(r.get("dropout", 0.0))
    drop = max(0.0, min(0.9, drop))

    center = (tg or {}).get("center_index", None)
    try:
        center = int(center) if center is not None else (T - 1) // 2
    except Exception:
        center = (T - 1) // 2
    center = max(0, min(T - 1, center))

    idx = tf.range(T, dtype=tf.int32)
    rel = idx - tf.constant(center, dtype=tf.int32)
    rel_shift = rel + tf.constant(T - 1, dtype=tf.int32)  # [0..2T-2]

    # (T, dim)
    emb = layers.Embedding(input_dim=2 * T, output_dim=dim, name=f"{name_prefix}_emb")(rel_shift)
    emb = layers.Dropout(drop, name=f"{name_prefix}_drop")(emb)

    # Project to model width (T, D)
    D = h.shape[-1]
    if D is None:
        raise ValueError(
            f"[ENCODER_FACTORY] rel_time_encoding needs a known channel dim, got h.shape={h.shape}. "
            "Set encoder.hidden/encoder.d_model so temporal_in_proj has fixed width."
        )
    emb = layers.Dense(int(D), name=f"{name_prefix}_proj")(emb)

    # Expand to (1, T, D) so it broadcasts over batch when added to (B, T, D)
    emb = layers.Lambda(lambda e: tf.expand_dims(e, axis=0), name=f"{name_prefix}_expand_b")(emb)

    return layers.Add(name=f"{name_prefix}_add")([h, emb])


def _build_temporal_sequence_encoder(config: Dict[str, Any], x_in) -> Any:
    """
    Temporal "GNN" encoder implemented as masked self-attention blocks.

    Reads:
      encoder.temporal_graph.topology
      encoder.temporal_graph.dilations
      encoder.temporal_graph.window_radius / center_index
      encoder.temporal_graph.depth
      encoder.temporal_graph.dropout
      encoder.temporal_graph.num_heads
      encoder.temporal_graph.ffn_mult
      encoder.temporal_graph.mask_dropout
      encoder.temporal_graph.rel_time_encoding.*
    """
    from tensorflow.keras import layers

    enc = config.get("encoder", {}) or {}
    tg = enc.get("temporal_graph", {}) if isinstance(enc, dict) else {}
    tg = tg or {}

    T = int(x_in.shape[1]) if x_in.shape[1] is not None else _resolve_input_TF(config)[0]

    # Prefer encoder-local width to avoid silent mismatch
    d_model = int(
        (enc.get("d_model") if isinstance(enc, dict) and enc.get("d_model") is not None else
         enc.get("hidden")  if isinstance(enc, dict) and enc.get("hidden")  is not None else
         config.get("d_model", 128))
    )

    depth = int(tg.get("depth", 1))
    depth = max(1, depth)

    dropout = float(tg.get("dropout", 0.0))
    dropout = max(0.0, min(0.9, dropout))

    num_heads = int(tg.get("num_heads", 4))
    num_heads = max(1, num_heads)
    key_dim = max(1, d_model // num_heads)

    ffn_mult = float(tg.get("ffn_mult", 4.0))
    ffn_mult = max(1.0, min(16.0, ffn_mult))
    ffn_dim = max(8, int(d_model * ffn_mult))

    mask_dropout = float(tg.get("mask_dropout", 0.0))
    mask_dropout = max(0.0, min(0.95, mask_dropout))

    # Input projection (B,T,d_model)
    h = layers.Dense(d_model, name="temporal_in_proj")(x_in)

    # Optional relative-time encoding (broadcast-safe in rev E)
    h = _apply_rel_time_encoding(h, T=T, tg=tg, name_prefix="rel_time")

    # Static boolean mask + tiling/dropout layer
    attn_mask_bool = _build_temporal_mask(T, tg)  # (1,T,T) bool
    mask_layer = _make_temporal_mask_tile_dropout_layer(attn_mask_bool, T=T, mask_dropout=mask_dropout)

    for li in range(depth):
        mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout,
            name=f"temporal_mha_{li}",
        )

        # NOTE: mask_layer will see training=None during graph build;
        # at runtime it may be called with training propagated by Keras.
        mask_b = mask_layer(h)  # (B,T,T) float mask
        h_attn = mha(h, h, attention_mask=mask_b)
        h_attn = layers.Dropout(dropout, name=f"temporal_attn_drop_{li}")(h_attn)
        h = layers.LayerNormalization(name=f"temporal_attn_ln_{li}")(h + h_attn)

        # FFN
        f = layers.Dense(ffn_dim, activation="gelu", name=f"temporal_ffn1_{li}")(h)
        f = layers.Dropout(dropout, name=f"temporal_ffn_drop_{li}")(f)
        f = layers.Dense(d_model, name=f"temporal_ffn2_{li}")(f)
        f = layers.Dropout(dropout, name=f"temporal_ffn_out_drop_{li}")(f)
        h = layers.LayerNormalization(name=f"temporal_ffn_ln_{li}")(h + f)

    return h


# --------------------------------
# Factory Builders
# --------------------------------
def build_encoder_inputs(config: dict) -> List[Any]:
    """
    Returns Keras Input tensors.

    Temporal + XCA + CNN variants are x-only (no adjacency).
    All other variants default to x + adj (legacy).
    """
    from tensorflow import keras

    T, F, tf_src = _resolve_input_TF_with_source(config)
    x_in = keras.Input(shape=(T, F), name="x_in")

    variant = _resolve_variant(config)

    # Determine adjacency requirement (must match returned inputs)
    adjacency_enabled = not (_is_xca_variant(variant) or _is_temporal_variant(variant) or variant in ("cnn", "cnn_attn"))

    if _debug_enabled(config):
        print(
            f"[ENCODER_FACTORY] build_encoder_inputs(): variant={variant} T={T} F={F} (from {tf_src})",
            flush=True,
        )
        print(
            f"[ENCODER_FACTORY] build_encoder_inputs(): adjacency_enabled={bool(adjacency_enabled)}",
            flush=True,
        )

    if not adjacency_enabled:
        return [x_in]

    adj_in = keras.Input(shape=(T - 1, 4, 4), name="adj_in")
    return [x_in, adj_in]


def build_encoder(config: dict, inputs: List[Any]) -> Tuple[Any, Dict[str, Any]]:
    """
    Builds the encoder trunk (sequence encoder) and returns:
      (h_seq, meta)
    where h_seq is a tensor produced by the encoder trunk called on `inputs`.
    """
    from tensorflow.keras import Model

    variant = _resolve_variant(config)
    x_in = inputs[0]

    adjacency_enabled = (len(inputs) > 1)

    meta = {
        "variant": variant,
        "timesteps": int(x_in.shape[1] or _resolve_input_TF(config)[0]),
        "adjacency_enabled": bool(adjacency_enabled),
    }

    if _debug_enabled(config):
        try:
            print(
                _summarize_encoder_spec(config, resolved_variant=variant, adjacency_enabled=adjacency_enabled),
                flush=True,
            )
        except Exception:
            print(f"[ENCODER_FACTORY][CONFIG] (failed to summarize encoder spec) variant={variant}", flush=True)

    # Select trunk tensor
    if _is_temporal_variant(variant):
        h_seq_out = _build_temporal_sequence_encoder(config, x_in)
    elif _is_xca_variant(variant):
        from models.xca import build_xca_sequence_encoder
        h_seq_out = build_xca_sequence_encoder(config, x_in, variant=variant)
    elif variant in ("cnn", "cnn_attn"):
        h_seq_out = _cnn_backbone_2d_seq(x_in, config)
    else:
        # Default/Fallback to basic CNN
        h_seq_out = _cnn_backbone_2d_seq(x_in, config)

    # --- CRITICAL: wrap trunk as Model for proper variable tracking ---
    trunk = Model(inputs=inputs, outputs=h_seq_out, name=f"encoder_trunk_{variant}")

    # Re-call the model on the inputs to ensure functional graph intact
    h_seq = trunk(inputs)

    if _debug_enabled(config):
        try:
            enc = config.get("encoder", {}) or {}
            tg = enc.get("temporal_graph", {}) if isinstance(enc, dict) else {}
            topo = _norm((tg or {}).get("topology", ""))
            dils = (tg or {}).get("dilations", None)
            depth = (tg or {}).get("depth", None)
            print(f"[ENCODER_FACTORY] Trunk build complete. Variant={variant} T={meta['timesteps']}", flush=True)
            if _is_temporal_variant(variant):
                print(f"[ENCODER_FACTORY] Temporal knobs: topology={topo} dilations={dils} depth={depth}", flush=True)
        except Exception:
            print(f"[ENCODER_FACTORY] Trunk build complete. Variant={variant}", flush=True)

    return h_seq, meta
