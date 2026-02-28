#!/usr/bin/env python3
"""
encoder_factory.py
----------------------------------------------------------------------
Unified encoder input + trunk builder.

DROP-IN (updated 2026-02-27, rev J)

REV J (NEW: 2-layer temporal pre-GCN filter before CNN):
- Adds optional encoder.pre_gnn.* block that applies a small temporal
  message-passing "filter" BEFORE the CNN trunk.
- Implements vector-gated message passing over a chain / dilated-chain:
    gate(t<-nbr) = sigmoid(Dense([h_t, h_nbr]))   (vector gate, per-feature)
    msg(t<-nbr)  = gate ⊙ Dense(h_nbr)
    agg          = mean(msgs over neighbors)
    update       = LN(h + MLP(agg))
- Projects hidden back to 32 and applies gated residual:
    x_filtered = x + alpha * Dense(32)(h)
  where alpha is learnable scalar initialized by pre_gnn.gate_init.
- CNN trunk remains unchanged and operates on the filtered (B,T,32).

Config (YAML) example:

encoder:
  type: cnn
  name: cnn
  hidden: 128
  dropout: 0.10
  l2: 1.0e-4
  cnn_depth: 5
  cnn_kernel_time_per_block: [9, 3, 3, 3, 3]
  cnn_kernel_bits_per_block: [1, 3, 3, 3, 3]
  cnn_strides_time: [3, 3, 3, 1, 1]
  pooling: center_flatten
  center_pool_width: 3

  pre_gnn:
    enabled: true
    type: gcn
    depth: 2
    d_model: 128
    dropout: 0.10
    gate_init: 0.10
    topology: chain_dilated
    dilations: [1, 2, 4, 8, 16, 32]
    rel_time_encoding:
      enabled: false
      dim: 16
      dropout: 0.0

Keeps REV I behavior:
- CNN per-block kernel schedules
- bit-local kernels, time-only strides
- pooling: gap2d | center | center_flatten
- optional residual connections, optional 1x1 mix
- rel_time_encoding broadcast-safe
- Keras 3 compatibility (no learning_phase), mask dropout layer + output shape helper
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


def _coerce_int_list(v: Any) -> Optional[List[int]]:
    if v is None:
        return None
    if not isinstance(v, (list, tuple)):
        return None
    out: List[int] = []
    for x in v:
        try:
            out.append(int(x))
        except Exception:
            pass
    return out if out else None


def _sanitize_k_bits(kb: int) -> int:
    kb = max(1, int(kb))
    if kb % 2 == 0:
        kb += 1
    return min(kb, 31)


def _sanitize_k_time(kt: int) -> int:
    return max(1, int(kt))


def _resolve_kernel_schedules(
    config: Dict[str, Any],
    *,
    enc: Dict[str, Any],
    depth: int,
    k_time_scalar: int,
    k_bits_scalar: int,
) -> Tuple[List[int], List[int], bool]:
    """
    Returns (k_time_sched, k_bits_sched, used_schedule).

    Schedule keys (preferred in encoder.* then top-level mirrors):
      - cnn_kernel_time_per_block
      - cnn_kernel_bits_per_block
    """
    kt_sched = _coerce_int_list(enc.get("cnn_kernel_time_per_block", config.get("cnn_kernel_time_per_block", None)))
    kb_sched = _coerce_int_list(enc.get("cnn_kernel_bits_per_block", config.get("cnn_kernel_bits_per_block", None)))

    used_schedule = (kt_sched is not None) or (kb_sched is not None)

    if kt_sched is None:
        kt_sched = [k_time_scalar] * depth
    if kb_sched is None:
        kb_sched = [k_bits_scalar] * depth

    if len(kt_sched) < depth:
        kt_sched = kt_sched + [kt_sched[-1]] * (depth - len(kt_sched))
    if len(kb_sched) < depth:
        kb_sched = kb_sched + [kb_sched[-1]] * (depth - len(kb_sched))

    kt_sched = kt_sched[:depth]
    kb_sched = kb_sched[:depth]

    kt_sched = [_sanitize_k_time(x) for x in kt_sched]
    kb_sched = [_sanitize_k_bits(x) for x in kb_sched]
    return kt_sched, kb_sched, used_schedule


# -------------------------
# Pre-GNN (temporal filter) helpers (REV J)
# -------------------------
def _get_pre_gnn_cfg(enc: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reads encoder.pre_gnn.* config.
    """
    pg = enc.get("pre_gnn", {}) if isinstance(enc, dict) else {}
    if not isinstance(pg, dict):
        pg = {}

    # rel_time_encoding nested
    rte = pg.get("rel_time_encoding", {}) or {}
    if not isinstance(rte, dict):
        rte = {}

    out: Dict[str, Any] = {
        "enabled": bool(pg.get("enabled", False)),
        "type": _norm(pg.get("type", "gcn")),  # gcn implemented here
        "depth": int(pg.get("depth", 2)),
        "d_model": int(pg.get("d_model", pg.get("hidden", 128))),
        "dropout": float(pg.get("dropout", 0.10)),
        "topology": _norm(pg.get("topology", "chain_dilated")),  # chain | chain_dilated
        "dilations": pg.get("dilations", [1, 2, 4, 8, 16, 32]),
        "gate_init": float(pg.get("gate_init", 0.10)),  # scalar alpha init
        "rel_time_enabled": bool(rte.get("enabled", False)),
        "rel_time_dim": int(rte.get("dim", 16)),
        "rel_time_dropout": float(rte.get("dropout", 0.0)),
    }

    out["depth"] = max(1, int(out["depth"]))
    out["d_model"] = max(8, int(out["d_model"]))
    out["dropout"] = max(0.0, min(0.9, float(out["dropout"])))
    out["gate_init"] = max(0.0, min(1.0, float(out["gate_init"])))

    # sanitize dilations
    try:
        dils = [int(d) for d in (out["dilations"] or [])]
        dils = [d for d in dils if d > 0]
    except Exception:
        dils = [1]
    out["dilations"] = dils if dils else [1]

    if out["topology"] not in ("chain", "chain_dilated"):
        out["topology"] = "chain"

    return out


def _shift_time(t, d: int, *, direction: str):
    """
    Shift along time axis with ZERO padding (no wrap).
    t: (B,T,D)
    direction:
      - "left":  neighbor at t-d  (past)
      - "right": neighbor at t+d  (future)
    """
    import tensorflow as tf

    d = int(d)
    if d <= 0:
        return t
    B = tf.shape(t)[0]
    T = tf.shape(t)[1]
    D = tf.shape(t)[2]
    z = tf.zeros((B, d, D), dtype=t.dtype)

    if direction == "left":
        core = t[:, : tf.maximum(0, T - d), :]
        return tf.concat([z, core], axis=1)
    else:
        core = t[:, d:, :]
        return tf.concat([core, z], axis=1)


def _pre_gcn_filter(x_in, *, config: Dict[str, Any], enc: Dict[str, Any], name_prefix: str = "pregcn"):
    """
    Temporal message-passing filter (REV J).

    Input:  x_in (B,T,F)  where F is expected 32
    Output: x_out (B,T,F)

    Uses vector-gated neighbor messages (chain / dilated-chain), depth layers:
      gate = sigmoid(Dense([h_t, h_nbr]))          (B,T,D)
      msg  = gate ⊙ Dense(h_nbr)                  (B,T,D)
      agg  = mean(msg over neighbors)             (B,T,D)
      h    = LN(h + MLP(agg))                     (B,T,D)

    Then project back to F and apply gated residual:
      x_out = x_in + alpha * Dense(F)(h)
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    pg = _get_pre_gnn_cfg(enc)
    if not pg.get("enabled", False):
        return x_in

    if _norm(pg.get("type", "gcn")) not in ("gcn", "pregcn", "temporal_gcn"):
        return x_in

    # Shapes
    T = int(x_in.shape[1]) if x_in.shape[1] is not None else _resolve_input_TF(config)[0]
    F = int(x_in.shape[2]) if x_in.shape[2] is not None else _resolve_input_TF(config)[1]

    D = int(pg["d_model"])
    depth = int(pg["depth"])
    drop = float(pg["dropout"])

    # Learnable scalar gate alpha
    class ScalarAlpha(layers.Layer):
        def __init__(self, init_value: float, name: str):
            super().__init__(name=name)
            self.init_value = float(init_value)

        def build(self, input_shape):
            self.alpha = self.add_weight(
                name="alpha",
                shape=(),
                initializer=tf.keras.initializers.Constant(self.init_value),
                trainable=True,
            )

        def call(self, x):
            return self.alpha * x

    # Project to hidden
    h = layers.Dense(D, name=f"{name_prefix}_in_proj")(x_in)

    # Optional relative-time encoding (helps disambiguate time position)
    if bool(pg.get("rel_time_enabled", False)):
        tg = {
            "center_index": (T - 1) // 2,
            "rel_time_encoding": {
                "enabled": True,
                "dim": int(pg.get("rel_time_dim", 16)),
                "dropout": float(pg.get("rel_time_dropout", 0.0)),
            },
        }
        h = _apply_rel_time_encoding(h, T=T, tg=tg, name_prefix=f"{name_prefix}_rel_time")

    # Neighbor offsets
    topo = _norm(pg.get("topology", "chain_dilated"))
    if topo == "chain":
        offsets = [1]
    else:
        offsets = list(pg.get("dilations", [1]))

    # Stacked MP layers
    for li in range(depth):
        msgs = []
        nbr_count = 0

        for d in offsets:
            # left (past) and right (future) neighbors with zero padding
            hL = layers.Lambda(
                lambda z, dd=int(d): _shift_time(z, dd, direction="left"),
                name=f"{name_prefix}_lshift_d{d}_l{li}",
            )(h)
            hR = layers.Lambda(
                lambda z, dd=int(d): _shift_time(z, dd, direction="right"),
                name=f"{name_prefix}_rshift_d{d}_l{li}",
            )(h)

            # vector gates: sigmoid(Dense([h, hNbr])) -> (B,T,D)
            gateL = layers.Concatenate(name=f"{name_prefix}_gateL_cat_d{d}_l{li}")([h, hL])
            gateL = layers.Dense(D, activation="sigmoid", name=f"{name_prefix}_gateL_d{d}_l{li}")(gateL)

            gateR = layers.Concatenate(name=f"{name_prefix}_gateR_cat_d{d}_l{li}")([h, hR])
            gateR = layers.Dense(D, activation="sigmoid", name=f"{name_prefix}_gateR_d{d}_l{li}")(gateR)

            # message transforms
            mL = layers.Dense(D, name=f"{name_prefix}_mL_proj_d{d}_l{li}")(hL)
            mR = layers.Dense(D, name=f"{name_prefix}_mR_proj_d{d}_l{li}")(hR)

            mL = layers.Multiply(name=f"{name_prefix}_mL_gate_d{d}_l{li}")([gateL, mL])
            mR = layers.Multiply(name=f"{name_prefix}_mR_gate_d{d}_l{li}")([gateR, mR])

            msgs.append(mL)
            msgs.append(mR)
            nbr_count += 2

        # aggregate (mean)
        if len(msgs) == 1:
            agg = msgs[0]
        else:
            agg = layers.Add(name=f"{name_prefix}_agg_add_l{li}")(msgs)
        agg = layers.Lambda(
            lambda z, n=float(max(1, nbr_count)): z / n,
            name=f"{name_prefix}_agg_mean_l{li}",
        )(agg)

        # update MLP + residual + LN
        u = layers.Dense(D * 4, activation="gelu", name=f"{name_prefix}_ff1_l{li}")(agg)
        u = layers.Dropout(drop, name=f"{name_prefix}_ff_drop_l{li}")(u)
        u = layers.Dense(D, name=f"{name_prefix}_ff2_l{li}")(u)
        u = layers.Dropout(drop, name=f"{name_prefix}_ff_out_drop_l{li}")(u)

        h = layers.LayerNormalization(name=f"{name_prefix}_ln_l{li}")(layers.Add()([h, u]))

    # Back to bits/features
    delta = layers.Dense(F, name=f"{name_prefix}_to_bits")(h)
    delta = ScalarAlpha(float(pg.get("gate_init", 0.10)), name=f"{name_prefix}_alpha")(delta)
    x_out = layers.Add(name=f"{name_prefix}_residual_add")([x_in, delta])
    return x_out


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
    t_depth = tg.get("depth", None)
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

    # CNN knobs
    cnn = enc if isinstance(enc, dict) else {}

    # pre_gnn knobs (REV J)
    pg = _get_pre_gnn_cfg(cnn) if isinstance(cnn, dict) else {"enabled": False}

    k_time = int(cnn.get("cnn_kernel_time", config.get("cnn_kernel_time", 9)))
    k_time = _sanitize_k_time(k_time)

    k_bits = int(cnn.get("cnn_kernel_bits", config.get("cnn_kernel_bits", 3)))
    k_bits = _sanitize_k_bits(k_bits)

    s_time_scalar = cnn.get("cnn_stride_time", config.get("cnn_stride_time", 3))

    cnn_depth = cnn.get("cnn_depth", config.get("cnn_depth", 2))
    try:
        cnn_depth = int(cnn_depth)
    except Exception:
        cnn_depth = 2
    cnn_depth = max(1, cnn_depth)

    strides_time = cnn.get("cnn_strides_time", config.get("cnn_strides_time", None))
    if strides_time is None:
        try:
            s = int(s_time_scalar)
        except Exception:
            s = 3
        s = max(1, s)
        strides_time = [s] * cnn_depth
    else:
        try:
            strides_time = [max(1, int(x)) for x in (strides_time or [])]
        except Exception:
            strides_time = [max(1, int(s_time_scalar))] * cnn_depth
        if not strides_time:
            strides_time = [max(1, int(s_time_scalar))] * cnn_depth
        if len(strides_time) < cnn_depth:
            strides_time = strides_time + [strides_time[-1]] * (cnn_depth - len(strides_time))
        strides_time = strides_time[:cnn_depth]

    # Per-block kernel schedules (rev I)
    kt_sched, kb_sched, used_sched = _resolve_kernel_schedules(
        config, enc=cnn, depth=cnn_depth, k_time_scalar=k_time, k_bits_scalar=k_bits
    )

    filters_list = cnn.get("cnn_filters", config.get("cnn_filters", None))
    if filters_list is None:
        filters_list = None
    else:
        try:
            filters_list = [max(1, int(x)) for x in (filters_list or [])]
        except Exception:
            filters_list = None

    use_1x1 = bool(cnn.get("cnn_use_1x1_mix", config.get("cnn_use_1x1_mix", True)))
    mix_f = cnn.get("cnn_mix_filters", config.get("cnn_mix_filters", None))
    pooling = _norm(cnn.get("pooling", config.get("cnn_pooling", "gap2d")))
    center_w = cnn.get("center_pool_width", config.get("center_pool_width", 1))

    cnn_residual = cnn.get("cnn_residual", config.get("cnn_residual", None))

    lines: List[str] = []
    lines.append("[ENCODER_FACTORY][CONFIG] ----------------------------------------")
    if base_yaml or override_path:
        lines.append(f"[ENCODER_FACTORY][CONFIG] base_yaml={base_yaml}  override={override_path}")
    lines.append(
        f"[ENCODER_FACTORY][CONFIG] model_type={mt}  encoder_type/name={et}  resolved_variant={resolved_variant}"
    )
    lines.append(f"[ENCODER_FACTORY][CONFIG] input(T,F)=({T},{F})  source={tf_src}")
    lines.append(f"[ENCODER_FACTORY][CONFIG] adjacency_enabled={bool(adjacency_enabled)}")

    if resolved_variant in ("cnn", "cnn_attn"):
        if pg.get("enabled", False):
            lines.append("[ENCODER_FACTORY][CONFIG] pre_gnn (temporal filter, revJ):")
            lines.append(
                f"  type={pg.get('type')} depth={pg.get('depth')} d_model={pg.get('d_model')} "
                f"dropout={pg.get('dropout')} gate_init={pg.get('gate_init')}"
            )
            lines.append(
                f"  topology={pg.get('topology')} dilations={pg.get('dilations')} rel_time={pg.get('rel_time_enabled')}"
            )
        lines.append("[ENCODER_FACTORY][CONFIG] cnn_backbone(revI):")
        if used_sched:
            lines.append(
                f"  conv2d: kernel_time={kt_sched} kernel_bits={kb_sched} strides_time={strides_time} "
                f"stride_bits=1 padding=same depth={cnn_depth}"
            )
        else:
            lines.append(
                f"  conv2d: kernel=({k_time},{k_bits}) strides_time={strides_time} stride_bits=1 "
                f"padding=same depth={cnn_depth}"
            )
        lines.append(f"  filters={filters_list if filters_list is not None else '(auto)'}")
        lines.append(f"  residual={cnn_residual if cnn_residual is not None else '(auto)'}")
        lines.append(f"  mix_1x1: enabled={use_1x1}  mix_filters={mix_f}")
        lines.append(f"  pooling={pooling}  center_pool_width={center_w}  (cnn returns pooled vector)")

    if _is_temporal_variant(resolved_variant):
        lines.append("[ENCODER_FACTORY][CONFIG] temporal_graph:")
        lines.append(f"  topology={topo}  dilations={dils}  depth={t_depth}  num_heads={num_heads}")
        lines.append(f"  dropout={drop}  ffn_mult={ffn_mult}  mask_dropout={mask_drop}")
        lines.append(f"  center_index={center}  window_radius={win_r}")
        lines.append(f"  rel_time_encoding: enabled={r_enabled}  dim={r_dim}  dropout={r_drop}")

    lines.append("[ENCODER_FACTORY][CONFIG] ----------------------------------------")
    return "\n".join(lines)


# -------------------------
# 2D CNN backbone (REV I + pre-GNN filter REV J)
# -------------------------
def _cnn_backbone_2d_pooled(x_in, config: dict, name: str = "cnn2d"):
    """
    CNN trunk:
      - operate on (T,32) as (T,32,1)
      - Conv2D kernel=(k_time,k_bits) with strides (s_time,1) (downsample time only)
      - OPTIONAL per-block kernels via *_per_block schedules
      - optional residual connections between conv blocks
      - optional (1,1) mixing conv
      - pooling:
          * gap2d          -> GlobalAveragePooling2D over time+bits
          * center         -> slice center time window then mean(time) then mean(bits) -> (B,C)
          * center_flatten -> slice center time window then mean(time) then FLATTEN(bits*C) -> Dense -> (B,d_model)
      - returns vector (B, d_model)

    REV J:
      - optional pre_gnn filter applied to x_in BEFORE CNN.
    """
    from tensorflow.keras import layers, regularizers
    import tensorflow as tf

    enc = config.get("encoder", {}) or {}
    if not isinstance(enc, dict):
        enc = {}

    # Allow knobs from encoder.* or top-level mirrors (for schema drift)
    d_model = int(enc.get("d_model", enc.get("hidden", config.get("cnn_d_model", 128))))
    dropout = float(enc.get("dropout", config.get("cnn_dropout", 0.1)))
    l2v = float(enc.get("l2", config.get("cnn_l2", 1e-4)))
    l2 = regularizers.l2(l2v) if l2v > 0 else None

    k_time = int(enc.get("cnn_kernel_time", config.get("cnn_kernel_time", 9)))
    k_time = _sanitize_k_time(k_time)

    # bit-local kernel (odd)
    k_bits = int(enc.get("cnn_kernel_bits", config.get("cnn_kernel_bits", 3)))
    k_bits = _sanitize_k_bits(k_bits)

    # --- Taller encoder knobs (rev G/H/I) ---
    depth = enc.get("cnn_depth", config.get("cnn_depth", 2))
    try:
        depth = int(depth)
    except Exception:
        depth = 2
    depth = max(1, depth)

    # Strides over time: prefer per-block list, else scalar replicated
    strides_time = enc.get("cnn_strides_time", config.get("cnn_strides_time", None))
    if strides_time is None:
        s_time = int(enc.get("cnn_stride_time", config.get("cnn_stride_time", 3)))
        s_time = max(1, s_time)
        strides_time = [s_time] * depth
    else:
        try:
            strides_time = [max(1, int(s)) for s in (strides_time or [])]
        except Exception:
            s_time = int(enc.get("cnn_stride_time", config.get("cnn_stride_time", 3)))
            s_time = max(1, s_time)
            strides_time = [s_time] * depth
        if not strides_time:
            s_time = int(enc.get("cnn_stride_time", config.get("cnn_stride_time", 3)))
            s_time = max(1, s_time)
            strides_time = [s_time] * depth
        if len(strides_time) < depth:
            strides_time = strides_time + [strides_time[-1]] * (depth - len(strides_time))
        strides_time = strides_time[:depth]

    # NEW: per-block kernel schedules (rev I)
    k_time_sched, k_bits_sched, _used_sched = _resolve_kernel_schedules(
        config, enc=enc, depth=depth, k_time_scalar=k_time, k_bits_scalar=k_bits
    )

    # Filters schedule:
    filters_list = enc.get("cnn_filters", config.get("cnn_filters", None))
    if filters_list is not None:
        try:
            filters_list = [max(1, int(f)) for f in (filters_list or [])]
        except Exception:
            filters_list = None

    if filters_list is None:
        if depth == 2:
            filters_list = [max(8, d_model // 16), max(16, d_model // 8)]
        else:
            base = max(8, d_model // (2 ** max(1, depth - 1)))
            filters_list = [min(d_model, base * (2 ** i)) for i in range(depth)]
            filters_list[-1] = d_model

    if len(filters_list) < depth:
        filters_list = filters_list + [filters_list[-1]] * (depth - len(filters_list))
    filters_list = filters_list[:depth]

    use_1x1 = bool(enc.get("cnn_use_1x1_mix", config.get("cnn_use_1x1_mix", True)))
    mix_filters = enc.get("cnn_mix_filters", config.get("cnn_mix_filters", None))
    if mix_filters is None:
        mix_filters = d_model
    mix_filters = int(mix_filters)
    mix_filters = max(1, mix_filters)

    pooling = _norm(enc.get("pooling", config.get("cnn_pooling", "gap2d")))
    if pooling in ("globalavgpool2d", "global_average_pooling2d"):
        pooling = "gap2d"
    if pooling not in ("gap2d", "center", "center_flatten"):
        pooling = "gap2d"

    center_pool_width = enc.get("center_pool_width", config.get("center_pool_width", 1))
    try:
        center_pool_width = int(center_pool_width)
    except Exception:
        center_pool_width = 1
    center_pool_width = max(1, center_pool_width)

    # Residuals default: off for depth==2 (rev F feel), on for deeper
    cnn_residual = enc.get("cnn_residual", config.get("cnn_residual", None))
    if cnn_residual is None:
        cnn_residual = bool(depth > 2)
    else:
        cnn_residual = bool(cnn_residual)

    # Shapes
    T = int(x_in.shape[1]) if x_in.shape[1] is not None else _resolve_input_TF(config)[0]
    F = int(x_in.shape[2]) if x_in.shape[2] is not None else _resolve_input_TF(config)[1]

    # ------------------------------------------------------------
    # OPTIONAL: temporal pre-GCN filter BEFORE CNN (REV J)
    # ------------------------------------------------------------
    x_in = _pre_gcn_filter(x_in, config=config, enc=enc, name_prefix=f"{name}_pregcn")

    # (B,T,F) -> (B,T,F,1)
    x = layers.Reshape((T, F, 1), name=f"{name}_to_hw1")(x_in)

    def _proj_skip(skip, out_filters: int, stride_t: int, block_idx: int):
        return layers.Conv2D(
            filters=out_filters,
            kernel_size=(1, 1),
            strides=(stride_t, 1),
            padding="same",
            kernel_regularizer=l2,
            name=f"{name}_skipproj_{block_idx}",
        )(skip)

    h = x
    for i in range(depth):
        stride_t = int(strides_time[i])
        out_f = int(filters_list[i])

        kt = int(k_time_sched[i])
        kb = int(k_bits_sched[i])

        skip = h

        # Main conv (per-block kernel)
        h = layers.Conv2D(
            filters=out_f,
            kernel_size=(kt, kb),
            strides=(stride_t, 1),
            padding="same",
            kernel_regularizer=l2,
            name=f"{name}_conv{i+1}",
        )(h)
        h = layers.BatchNormalization(name=f"{name}_bn{i+1}")(h)
        h = layers.LeakyReLU(alpha=0.1, name=f"{name}_act{i+1}")(h)

        # Residual add with projection when shape changes
        if cnn_residual:
            need_proj = (stride_t != 1)
            try:
                in_ch = int(skip.shape[-1]) if skip.shape[-1] is not None else None
            except Exception:
                in_ch = None
            if in_ch is None or in_ch != out_f:
                need_proj = True
            if need_proj:
                skip = _proj_skip(skip, out_filters=out_f, stride_t=stride_t, block_idx=i + 1)

            h = layers.Add(name=f"{name}_resadd{i+1}")([h, skip])
            h = layers.BatchNormalization(name=f"{name}_resbn{i+1}")(h)
            h = layers.LeakyReLU(alpha=0.1, name=f"{name}_resact{i+1}")(h)

    # Optional 1x1 mixing (still useful after local bit convs)
    if use_1x1:
        h = layers.Conv2D(
            filters=mix_filters,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="same",
            kernel_regularizer=l2,
            name=f"{name}_mix_1x1",
        )(h)
        h = layers.LeakyReLU(alpha=0.1, name=f"{name}_mix_act")(h)

    h = layers.Dropout(dropout, name=f"{name}_drop")(h)

    # Pool/readout to vector
    if pooling == "gap2d":
        v = layers.GlobalAveragePooling2D(name=f"{name}_gap2d")(h)  # (B, C)

    elif pooling == "center":
        # Slice center along time, mean over time window, then mean over bits -> (B,C)
        def _center_pool_bits_mean(tensor):
            tlen = tf.shape(tensor)[1]
            c = tlen // 2
            w = tf.constant(center_pool_width, dtype=tf.int32)
            half = w // 2
            lo = tf.maximum(0, c - half)
            hi = tf.minimum(tlen, c + half + 1)

            win = tensor[:, lo:hi, :, :]       # (B, w', 32, C)
            win = tf.reduce_mean(win, axis=1)  # (B, 32, C)
            win = tf.reduce_mean(win, axis=1)  # (B, C)
            return win

        v = layers.Lambda(_center_pool_bits_mean, name=f"{name}_center_pool")(h)

    else:
        # center_flatten:
        # slice center along time, mean over time window -> (B, 32, C)
        # flatten bits*C -> Dense -> (B, d_model)
        def _center_slice_then_time_mean(tensor):
            tlen = tf.shape(tensor)[1]
            c = tlen // 2
            w = tf.constant(center_pool_width, dtype=tf.int32)
            half = w // 2
            lo = tf.maximum(0, c - half)
            hi = tf.minimum(tlen, c + half + 1)

            win = tensor[:, lo:hi, :, :]       # (B, w', 32, C)
            win = tf.reduce_mean(win, axis=1)  # (B, 32, C)
            return win

        center_feat = layers.Lambda(_center_slice_then_time_mean, name=f"{name}_center_time_mean")(h)
        flat = layers.Flatten(name=f"{name}_center_flatten")(center_feat)  # (B, 32*C)
        v = layers.Dense(d_model, activation="relu", kernel_regularizer=l2, name=f"{name}_center_readout")(flat)
        v = layers.Dropout(dropout, name=f"{name}_center_readout_drop")(v)
        return v

    # Final projection to d_model (for gap2d/center paths)
    v = layers.Dense(d_model, activation="relu", kernel_regularizer=l2, name=f"{name}_proj")(v)
    v = layers.Dropout(dropout, name=f"{name}_proj_drop")(v)
    return v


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
        for t in range(lo, hi + 1):
            mask[center][t] = True

    else:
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
            self._mask = tf.cast(attn_mask_bool, tf.bool)

        def compute_output_shape(self, input_shape):
            b = input_shape[0]
            return (b, T, T)

        def call(self, h, training=None):
            b = tf.shape(h)[0]
            m = tf.tile(self._mask, [b, 1, 1])
            m = tf.cast(m, tf.float32)

            if mask_dropout <= 0.0:
                return m

            if training is None:
                training = False

            def _apply_drop():
                keep = tf.cast(tf.random.uniform(tf.shape(m)) >= mask_dropout, tf.float32)
                diag = tf.eye(T, batch_shape=[b], dtype=tf.float32)
                keep = tf.maximum(keep, diag)
                return m * keep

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
    rel_shift = rel + tf.constant(T - 1, dtype=tf.int32)

    emb = layers.Embedding(input_dim=2 * T, output_dim=dim, name=f"{name_prefix}_emb")(rel_shift)
    emb = layers.Dropout(drop, name=f"{name_prefix}_drop")(emb)

    D = h.shape[-1]
    if D is None:
        raise ValueError(
            f"[ENCODER_FACTORY] rel_time_encoding needs a known channel dim, got h.shape={h.shape}. "
            "Set encoder.hidden/encoder.d_model so temporal_in_proj has fixed width."
        )
    emb = layers.Dense(int(D), name=f"{name_prefix}_proj")(emb)
    emb = layers.Lambda(lambda e: tf.expand_dims(e, axis=0), name=f"{name_prefix}_expand_b")(emb)

    return layers.Add(name=f"{name_prefix}_add")([h, emb])


def _build_temporal_sequence_encoder(config: Dict[str, Any], x_in) -> Any:
    """
    Temporal "GNN" encoder implemented as masked self-attention blocks.
    """
    from tensorflow.keras import layers

    enc = config.get("encoder", {}) or {}
    tg = enc.get("temporal_graph", {}) if isinstance(enc, dict) else {}
    tg = tg or {}

    T = int(x_in.shape[1]) if x_in.shape[1] is not None else _resolve_input_TF(config)[0]

    d_model = int(
        (enc.get("d_model") if isinstance(enc, dict) and enc.get("d_model") is not None else
         enc.get("hidden") if isinstance(enc, dict) and enc.get("hidden") is not None else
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

    h = layers.Dense(d_model, name="temporal_in_proj")(x_in)
    h = _apply_rel_time_encoding(h, T=T, tg=tg, name_prefix="rel_time")

    attn_mask_bool = _build_temporal_mask(T, tg)
    mask_layer = _make_temporal_mask_tile_dropout_layer(attn_mask_bool, T=T, mask_dropout=mask_dropout)

    for li in range(depth):
        mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout,
            name=f"temporal_mha_{li}",
        )

        mask_b = mask_layer(h)
        h_attn = mha(h, h, attention_mask=mask_b)
        h_attn = layers.Dropout(dropout, name=f"temporal_attn_drop_{li}")(h_attn)
        h = layers.LayerNormalization(name=f"temporal_attn_ln_{li}")(h + h_attn)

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

    adjacency_enabled = not (
        _is_xca_variant(variant) or _is_temporal_variant(variant) or variant in ("cnn", "cnn_attn")
    )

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
      (h_out, meta)

    NOTE:
      - temporal / xca variants typically return sequence (B,T,D)
      - cnn variants return vector (B,D)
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

    if _is_temporal_variant(variant):
        h_out = _build_temporal_sequence_encoder(config, x_in)
    elif _is_xca_variant(variant):
        from models.xca import build_xca_sequence_encoder
        h_out = build_xca_sequence_encoder(config, x_in, variant=variant)
    elif variant in ("cnn", "cnn_attn"):
        h_out = _cnn_backbone_2d_pooled(x_in, config)
    else:
        h_out = _cnn_backbone_2d_pooled(x_in, config)

    trunk = Model(inputs=inputs, outputs=h_out, name=f"encoder_trunk_{variant}")
    h = trunk(inputs)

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

    return h, meta