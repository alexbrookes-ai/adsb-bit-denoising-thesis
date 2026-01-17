from keras import ops
# training/losses.py
# ---------------------------------------------------------------------
# Drop-in (updated 2026-01-10, Fix for KerasTensor/GradientTape mismatch)
#
# Goals:
# - Graph-safe recon_type selection (no label-only sweeps under tf.function)
# - Stable BCE / entropy (clip probs), stable warmup, no traced-constant caching
# - IEEE-weighted BCE via eager module-scope tf.Variable weights (safe under tracing)
# - Optional posterior-quality regularizers: Brier / Entropy / ValidFloat (NaN/Inf mass)
# - Scope control: all | center | center_k (time axis only)
# - NEW: MDN/MoE Bernoulli NLL support (logits-stable, mixture logsumexp)
#
# FIXES APPLIED:
# - Added explicit tf.convert_to_tensor() on returns to satisfy tf.GradientTape
# - Hardened _maybe_debug_print against symbolic KerasTensors
# ---------------------------------------------------------------------

import tensorflow as tf
import numpy as np
from keras import ops


def _rank(x):
    """Return static rank as Python int when available, else None."""
    try:
        s = getattr(x, "shape", None)
        return None if s is None else s.rank
    except Exception:
        return None


# ---------------------------------------------------------------------
# Global loss config (set once from runner / builder)
# ---------------------------------------------------------------------
_LOSS_CFG = {
    "recon_type": "bce",
    "loss_scope": "all",          # "all" | "center" | "center_k"
    "center_k": 0,

    # soft-value knobs
    "soft_value_scope": "center",     # "center" | "all" | "center_k"
    "soft_value_center_k": 0,
    "soft_value_clip_abs": 200.0,
    "soft_value_lambda": 0.1,
    "huber_delta": 1.0,
    "soft_value_normalize": "none",   # "none" | "divide_by_scale"
    "soft_value_scale": 1.0,
    "soft_value_clip_err_abs": 0.0,
    "soft_value_warmup_steps": 0,
    "soft_value_use_padding_mask": True,
    "soft_value_debug": False,
    "soft_value_debug_every": 200,

    # IEEE layout for 32-bit float (bit 0 = sign, 1..8 exponent, 9..31 mantissa)
    "ieee": {
        "sign_idx": 0,
        "exp_start": 1,
        "exp_end": 9,
        "mant_start": 9,
        "mant_end": 32,
        "exp_bias": 127.0,
        "exp_min": 1.0,
        "exp_max": 254.0,
    },

    # Legacy IEEE-weighted BCE group multipliers
    "ieee_weight_sign": 6.0,
    "ieee_weight_exp": 3.0,
    "ieee_weight_mant": 1.0,

    # Optional per-field weights
    "ieee_field_weights": None,        # dict or None
    "ieee_weighted_scope": None,       # if set, overrides loss_scope for ieee-weighted variants

    # Posterior-quality knobs (safe defaults)
    "brier_lambda": 0.10,
    "entropy_lambda": 0.005,
    "entropy_scope": None,             # if set, overrides loss_scope for entropy term
    "validfloat_lambda": 0.02,
    "validfloat_forbid": ["nan", "inf"],
    "validfloat_scope": None,          # if set, overrides loss_scope for validfloat term

    # MDN knobs (defaults ok)
    "mdn_scope": None,                 # if set, overrides loss_scope for mdn_nll
}

# Soft-value warmup step counter
_SV_STEP = tf.Variable(0, dtype=tf.int64, trainable=False, name="soft_value_step")

# IEEE weights must be eager module-scope tf.Variable (safe under tracing)
_IEEE_W_VAR = tf.Variable(tf.ones([32], dtype="float32"), trainable=False, name="ieee_bit_weights")

# recon_type selection graph-safe id
_RECON_TYPE_TO_ID = {
    "bce": 0,
    "mse": 1,
    "bce_soft_value": 2,
    "bce_ieee_weighted": 3,
    "bce_ieee_weighted_brier": 4,
    "bce_ieee_weighted_entropy": 5,
    "bce_ieee_weighted_validfloat": 6,
    "mdn_moe_nll": 7,
}

# IMPORTANT: python int (NOT tf.Variable) to avoid CPU/GPU/XLA resource handle issues
_RECON_ID_PY = int(_RECON_TYPE_TO_ID["bce"])


def recon_type_id() -> int:
    return int(_RECON_ID_PY)


# ---------------------------------------------------------------------
# IEEE weight computation
# ---------------------------------------------------------------------
def _recompute_ieee_weight_vec_from_cfg() -> tf.Tensor:
    cfg = _LOSS_CFG
    ieee = cfg.get("ieee", {}) or {}

    s_i = int(ieee.get("sign_idx", 0))
    e0, e1 = int(ieee.get("exp_start", 1)), int(ieee.get("exp_end", 9))
    m0, m1 = int(ieee.get("mant_start", 9)), int(ieee.get("mant_end", 32))

    w = [1.0] * 32

    fw = cfg.get("ieee_field_weights", None)
    if isinstance(fw, dict) and fw:
        w_sign = float(fw.get("sign", cfg.get("ieee_weight_sign", 6.0)))
        w_exp_msb = float(fw.get("exp_msb", cfg.get("ieee_weight_exp", 3.0)))
        w_exp_lsb = float(fw.get("exp_lsb", cfg.get("ieee_weight_exp", 3.0)))
        w_mant_msb = float(fw.get("mant_msb", cfg.get("ieee_weight_mant", 1.0)))
        w_mant_lsb = float(fw.get("mant_lsb", cfg.get("ieee_weight_mant", 1.0)))

        if 0 <= s_i < 32:
            w[s_i] = w_sign

        e0c, e1c = max(0, e0), min(32, e1)
        e_len = max(0, e1c - e0c)
        e_split = e0c + (e_len // 2)
        for i in range(e0c, e_split):
            w[i] = w_exp_msb
        for i in range(e_split, e1c):
            w[i] = w_exp_lsb

        m0c, m1c = max(0, m0), min(32, m1)
        m_len = max(0, m1c - m0c)
        m_split = m0c + (m_len // 2)
        for i in range(m0c, m_split):
            w[i] = w_mant_msb
        for i in range(m_split, m1c):
            w[i] = w_mant_lsb

        return tf.constant(w, dtype="float32")

    w_sign = float(cfg.get("ieee_weight_sign", 6.0))
    w_exp = float(cfg.get("ieee_weight_exp", 3.0))
    w_mant = float(cfg.get("ieee_weight_mant", 1.0))

    w = [w_mant] * 32
    if 0 <= s_i < 32:
        w[s_i] = w_sign
    for i in range(max(0, e0), min(32, e1)):
        w[i] = w_exp
    for i in range(max(0, m0), min(32, m1)):
        w[i] = w_mant

    return tf.constant(w, dtype="float32")


def configure_loss(cfg: dict):
    global _LOSS_CFG
    if not cfg:
        return

    for k, v in cfg.items():
        if k == "ieee" and isinstance(v, dict):
            _LOSS_CFG["ieee"].update(v)
        else:
            _LOSS_CFG[k] = v

    global _RECON_ID_PY
    try:
        mode = str(_LOSS_CFG.get("recon_type", "bce")).lower().strip()
        _RECON_ID_PY = int(_RECON_TYPE_TO_ID.get(mode, _RECON_TYPE_TO_ID["bce"]))
    except Exception:
        _RECON_ID_PY = int(_RECON_TYPE_TO_ID["bce"])

    try:
        _IEEE_W_VAR.assign(_recompute_ieee_weight_vec_from_cfg())
    except Exception:
        pass


def reset_soft_value_warmup():
    try:
        _SV_STEP.assign(0)
    except Exception:
        pass


# ---------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------
def _per_sample_mean_over_time_bits(t):
    r = _rank(t)
    if r is not None:
        if r >= 3:
            return ops.mean(t, axis=(1, 2))
        if r == 2:
            return ops.mean(t, axis=1)
        return t
    return t


def _per_sample_mean_over_latent(t):
    r = _rank(t)
    if r is not None:
        if r == 3:
            return ops.mean(t, axis=(1, 2))
        if r == 2:
            return ops.mean(t, axis=1)
        return t
    return t


# ---------------------------------------------------------------------
# Base per-bit losses
# ---------------------------------------------------------------------
def _bce_per_bit(y_true, y_pred, eps=1e-7):
    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    return -(y_true * ops.log(y_pred) + (1.0 - y_true) * ops.log(1.0 - y_pred))


def _mse_per_bit(y_true, y_pred):
    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")
    return tf.square(y_true - y_pred)


# ---------------------------------------------------------------------
# Scope selection (time axis only)
# ---------------------------------------------------------------------
def _center_index(T):
    return ops.cast(T // 2, "int32")


def _apply_scope_timewise(per_elem_bt32, scope: str, center_k: int):
    scope = (scope or "all").lower()
    if _rank(per_elem_bt32) != 3:
        return per_elem_bt32

    if scope == "all":
        return per_elem_bt32

    T = ops.shape(per_elem_bt32)[1]
    c = _center_index(T)

    if scope == "center":
        return per_elem_bt32[:, c:c + 1, :]

    if scope == "center_k":
        k = int(center_k or 0)
        if k <= 0:
            return per_elem_bt32[:, c:c + 1, :]
        lo = ops.maximum(0, c - k)
        hi = ops.minimum(T, c + k + 1)
        return per_elem_bt32[:, lo:hi, :]

    return per_elem_bt32


# ---------------------------------------------------------------------
# IEEE-weighted BCE
# ---------------------------------------------------------------------
def _get_ieee_bit_weight_vec():
    return tf.identity(_IEEE_W_VAR)


def _get_scope_for_key(key: str, default_scope: str) -> str:
    v = _LOSS_CFG.get(key, None)
    if v is None or v == "":
        return default_scope
    return str(v).lower()


def _weighted_bce(y_true, y_pred, scope: str = "all", center_k: int = 0):
    per_elem = _bce_per_bit(y_true, y_pred)  # (B,T,32) or (B,32)
    if _rank(per_elem) == 3:
        per_elem = _apply_scope_timewise(per_elem, scope=scope, center_k=center_k)

    w = _get_ieee_bit_weight_vec()  # (32,)
    per_elem_w = per_elem * w

    per_sample = _per_sample_mean_over_time_bits(per_elem_w)
    return ops.mean(per_sample)


# ---------------------------------------------------------------------
# Posterior-quality regularizers
# ---------------------------------------------------------------------
def _brier_penalty(y_true, y_pred, scope: str = "all", center_k: int = 0):
    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")

    per_elem = tf.square(y_pred - y_true)
    if _rank(per_elem) == 3:
        per_elem = _apply_scope_timewise(per_elem, scope=scope, center_k=center_k)

    per_sample = _per_sample_mean_over_time_bits(per_elem)
    return ops.mean(per_sample)


def _entropy_penalty(y_pred, scope: str = "all", center_k: int = 0, eps: float = 1e-7):
    p = ops.cast(y_pred, "float32")
    p = tf.clip_by_value(p, eps, 1.0 - eps)

    ent = -(p * ops.log(p) + (1.0 - p) * ops.log(1.0 - p))
    if _rank(ent) == 3:
        ent = _apply_scope_timewise(ent, scope=scope, center_k=center_k)

    per_sample = _per_sample_mean_over_time_bits(ent)
    return ops.mean(per_sample)


def _nan_inf_prob_mass(y_pred, scope: str = "all", center_k: int = 0):
    cfg = _LOSS_CFG.get("ieee", {}) or {}
    e0, e1 = int(cfg.get("exp_start", 1)), int(cfg.get("exp_end", 9))
    m0, m1 = int(cfg.get("mant_start", 9)), int(cfg.get("mant_end", 32))

    p = ops.cast(y_pred, "float32")
    p = tf.clip_by_value(p, 1e-7, 1.0 - 1e-7)

    if _rank(p) == 3:
        p = _apply_scope_timewise(p, scope=scope, center_k=center_k)

    exp_bits = p[..., e0:e1]
    mant_bits = p[..., m0:m1]

    p_exp_all_ones = tf.reduce_prod(exp_bits, axis=-1)
    p_mant_all_zeros = tf.reduce_prod(1.0 - mant_bits, axis=-1)

    p_inf = p_exp_all_ones * p_mant_all_zeros
    p_nan = p_exp_all_ones * (1.0 - p_mant_all_zeros)

    if _rank(p_inf) == 2:
        p_inf = ops.mean(p_inf, axis=1)
        p_nan = ops.mean(p_nan, axis=1)

    forbid = _LOSS_CFG.get("validfloat_forbid", ["nan", "inf"])
    forbid = [str(x).lower() for x in (forbid or [])]

    penalty = tf.constant(0.0, "float32")
    if "inf" in forbid:
        penalty = penalty + ops.mean(p_inf)
    if "nan" in forbid:
        penalty = penalty + ops.mean(p_nan)

    return ops.cast(penalty, "float32")


# ---------------------------------------------------------------------
# Soft IEEE decode for bce_soft_value
# ---------------------------------------------------------------------
def _infer_padding_mask_from_y_true(y_true_bits):
    y = ops.cast(y_true_bits, "float32")
    if _rank(y) == 2:
        return tf.ones((tf.shape(y)[0],), dtype="float32")

    valid = tf.reduce_any(tf.not_equal(y, 0.0), axis=-1)  # (B,T)
    any_valid = tf.reduce_any(valid, axis=1)              # (B,)
    T = tf.shape(valid)[1]

    first = tf.argmax(ops.cast(valid, tf.int32), axis=1, output_type=tf.int32)

    valid_rev = tf.reverse(valid, axis=[1])
    last_rev = tf.argmax(ops.cast(valid_rev, tf.int32), axis=1, output_type=tf.int32)
    last = (T - 1) - last_rev

    idx = tf.range(T, dtype=tf.int32)[tf.newaxis, :]
    first_b = first[:, tf.newaxis]
    last_b = last[:, tf.newaxis]

    in_span = tf.logical_and(idx >= first_b, idx <= last_b)
    in_span = tf.logical_and(in_span, any_valid[:, tf.newaxis])
    return ops.cast(in_span, "float32")


def _clip_value(val, clip_abs: float):
    a = tf.constant(float(clip_abs), "float32")
    return tf.clip_by_value(val, -a, a)


def _clip_error(d, clip_abs: float):
    a = float(clip_abs)
    if not a or a <= 0:
        return d
    a_t = tf.constant(a, "float32")
    return tf.clip_by_value(d, -a_t, a_t)


def _soft_ieee754_value(bits_or_probs):
    cfg = _LOSS_CFG["ieee"]
    s_i = int(cfg["sign_idx"])
    e0, e1 = int(cfg["exp_start"]), int(cfg["exp_end"])
    m0, m1 = int(cfg["mant_start"]), int(cfg["mant_end"])
    bias = tf.constant(float(cfg["exp_bias"]), "float32")
    exp_min = tf.constant(float(cfg["exp_min"]), "float32")
    exp_max = tf.constant(float(cfg["exp_max"]), "float32")

    p = ops.cast(bits_or_probs, "float32")

    sign_bit = p[..., s_i]
    exp_bits = p[..., e0:e1]
    man_bits = p[..., m0:m1]

    sign = 1.0 - 2.0 * sign_bit

    exp_w = tf.constant([128, 64, 32, 16, 8, 4, 2, 1], "float32")
    exp_int = tf.tensordot(exp_bits, exp_w, axes=[[-1], [0]])
    exp_int = tf.clip_by_value(exp_int, exp_min, exp_max)
    exp_unbiased = exp_int - bias

    man_w = tf.constant([2.0 ** (-(j + 1)) for j in range(23)], "float32")
    mant = 1.0 + tf.tensordot(man_bits, man_w, axes=[[-1], [0]])

    val = sign * tf.pow(2.0, exp_unbiased) * mant

    clip_abs = float(_LOSS_CFG.get("soft_value_clip_abs", 0.0))
    if clip_abs and clip_abs > 0:
        val = _clip_value(val, clip_abs)
    return val


def _maybe_normalize_values(true_val, pred_val):
    mode = str(_LOSS_CFG.get("soft_value_normalize", "none")).lower()
    if mode != "divide_by_scale":
        return true_val, pred_val
    scale = float(_LOSS_CFG.get("soft_value_scale", 1.0))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    s = tf.constant(scale, "float32")
    return true_val / s, pred_val / s


def _lambda_with_warmup(base_lambda: float):
    warmup_steps = int(_LOSS_CFG.get("soft_value_warmup_steps", 0) or 0)
    if warmup_steps <= 0:
        return tf.constant(float(base_lambda), "float32")

    step = ops.cast(_SV_STEP, "float32")
    ws = tf.constant(float(warmup_steps), "float32")
    frac = tf.clip_by_value(step / ws, 0.0, 1.0)
    return tf.constant(float(base_lambda), "float32") * frac


def _soft_value_huber(y_true_bits, y_pred_probs, delta=1.0):
    true_val = _soft_ieee754_value(y_true_bits)
    pred_val = _soft_ieee754_value(y_pred_probs)
    true_u, pred_u = _maybe_normalize_values(true_val, pred_val)

    d = pred_u - true_u
    d = _clip_error(d, float(_LOSS_CFG.get("soft_value_clip_err_abs", 0.0)))

    abs_d = tf.abs(d)
    delta = tf.constant(float(delta), "float32")
    hub = tf.where(abs_d <= delta, 0.5 * tf.square(d), delta * (abs_d - 0.5 * delta))

    scope = str(_LOSS_CFG.get("soft_value_scope", "center")).lower()

    if _rank(hub) == 1:
        return ops.mean(hub)

    use_mask = bool(_LOSS_CFG.get("soft_value_use_padding_mask", True))
    mask = _infer_padding_mask_from_y_true(y_true_bits) if use_mask else tf.ones_like(hub, "float32")

    if scope == "center":
        T = tf.shape(hub)[1]
        c = _center_index(T)
        hub_c = hub[:, c]
        mask_c = mask[:, c]
        denom = tf.reduce_sum(mask_c) + 1e-8
        return tf.reduce_sum(hub_c * mask_c) / denom

    if scope == "center_k":
        k = int(_LOSS_CFG.get("soft_value_center_k", 0) or 0)
        T = tf.shape(hub)[1]
        c = _center_index(T)
        if k <= 0:
            hub_c = hub[:, c]
            mask_c = mask[:, c]
            denom = tf.reduce_sum(mask_c) + 1e-8
            return tf.reduce_sum(hub_c * mask_c) / denom
        lo = tf.maximum(0, c - k)
        hi = tf.minimum(T, c + k + 1)
        hub_w = hub[:, lo:hi]
        mask_w = mask[:, lo:hi]
        denom = tf.reduce_sum(mask_w) + 1e-8
        return tf.reduce_sum(hub_w * mask_w) / denom

    denom = tf.reduce_sum(mask) + 1e-8
    return tf.reduce_sum(hub * mask) / denom


def _maybe_debug_print(bce_scalar, sv, lam_eff):
    if not bool(_LOSS_CFG.get("soft_value_debug", False)):
        return

    # Fix: tf.print crashes on KerasTensor (symbolic).
    # We must explicitly convert to TF tensor to be safe in mix-backend envs.
    try:
        bce_t = tf.convert_to_tensor(bce_scalar)
        sv_t = tf.convert_to_tensor(sv)
        lam_t = tf.convert_to_tensor(lam_eff)
    except Exception:
        # If conversion fails (e.g. strict symbolic mode), skip printing
        return

    every = int(_LOSS_CFG.get("soft_value_debug_every", 200) or 200)
    step = ops.cast(_SV_STEP, tf.int64)
    do_print = tf.equal(step % ops.cast(every, tf.int64), 0)
    tf.cond(
        do_print,
        lambda: (tf.print("[loss] step=", step, " bce=", bce_t, " sv=", sv_t, " lam=", lam_t, " lam*sv=", lam_t * sv_t), tf.no_op())[1],
        lambda: tf.no_op(),
    )


# ---------------------------------------------------------------------
# reconstruction_loss (non-MDN)
# ---------------------------------------------------------------------
def reconstruction_loss(y_true, y_pred):
    base_scope = str(_LOSS_CFG.get("loss_scope", _LOSS_CFG.get("soft_value_scope", "all"))).lower()
    base_k = int(_LOSS_CFG.get("center_k", _LOSS_CFG.get("soft_value_center_k", 0)) or 0)

    rid = tf.constant(int(_RECON_ID_PY), dtype=tf.int32)

    def _loss_bce():
        per_elem = _bce_per_bit(y_true, y_pred)
        if _rank(per_elem) == 3:
            per_elem = _apply_scope_timewise(per_elem, scope=base_scope, center_k=base_k)
        per_sample = _per_sample_mean_over_time_bits(per_elem)
        return ops.mean(per_sample)

    def _loss_mse():
        per_elem = _mse_per_bit(y_true, y_pred)
        if _rank(per_elem) == 3:
            per_elem = _apply_scope_timewise(per_elem, scope=base_scope, center_k=base_k)
        per_sample = _per_sample_mean_over_time_bits(per_elem)
        return ops.mean(per_sample)

    def _loss_soft_value():
        per_elem = _bce_per_bit(y_true, y_pred)
        if _rank(per_elem) == 3:
            per_elem = _apply_scope_timewise(per_elem, scope=base_scope, center_k=base_k)
        per_sample = _per_sample_mean_over_time_bits(per_elem)
        bce_scalar = ops.mean(per_sample)

        base_lam = float(_LOSS_CFG.get("soft_value_lambda", 0.1))
        lam_eff = _lambda_with_warmup(base_lam)
        delta = float(_LOSS_CFG.get("huber_delta", 1.0))
        sv = _soft_value_huber(y_true, y_pred, delta=delta)
        _maybe_debug_print(bce_scalar, sv, lam_eff)

        try:
            # Fix: read_value=False is safer inside loops/graphs
            _SV_STEP.assign_add(1, read_value=False)
        except Exception:
            pass

        return bce_scalar + lam_eff * sv

    def _loss_ieee_weighted():
        scope = _get_scope_for_key("ieee_weighted_scope", base_scope)
        return _weighted_bce(y_true, y_pred, scope=scope, center_k=base_k)

    def _loss_ieee_weighted_brier():
        scope = _get_scope_for_key("ieee_weighted_scope", base_scope)
        base = _weighted_bce(y_true, y_pred, scope=scope, center_k=base_k)
        lam = float(_LOSS_CFG.get("brier_lambda", 0.10))
        brier = _brier_penalty(y_true, y_pred, scope=scope, center_k=base_k)
        return base + tf.constant(lam, "float32") * brier

    def _loss_ieee_weighted_entropy():
        scope = _get_scope_for_key("ieee_weighted_scope", base_scope)
        base = _weighted_bce(y_true, y_pred, scope=scope, center_k=base_k)
        lam = float(_LOSS_CFG.get("entropy_lambda", 0.005))
        ent_scope = _get_scope_for_key("entropy_scope", scope)
        ent = _entropy_penalty(y_pred, scope=ent_scope, center_k=base_k)
        return base + tf.constant(lam, "float32") * ent

    def _loss_ieee_weighted_validfloat():
        scope = _get_scope_for_key("ieee_weighted_scope", base_scope)
        base = _weighted_bce(y_true, y_pred, scope=scope, center_k=base_k)
        lam = float(_LOSS_CFG.get("validfloat_lambda", 0.02))
        vf_scope = _get_scope_for_key("validfloat_scope", scope)
        pen = _nan_inf_prob_mass(y_pred, scope=vf_scope, center_k=base_k)
        return base + tf.constant(lam, "float32") * pen

    def _loss_mdn_fallback():
        return _loss_bce()

    branch_fns = [
        _loss_bce,                    # 0
        _loss_mse,                    # 1
        _loss_soft_value,             # 2
        _loss_ieee_weighted,          # 3
        _loss_ieee_weighted_brier,    # 4
        _loss_ieee_weighted_entropy,  # 5
        _loss_ieee_weighted_validfloat,  # 6
        _loss_mdn_fallback,           # 7
    ]
    rid_safe = tf.clip_by_value(rid, 0, len(branch_fns) - 1)
    # Fix: Ensure final output is explicitly a TF Tensor for GradientTape compatibility
    res = tf.switch_case(branch_index=rid_safe, branch_fns=branch_fns, default=_loss_bce)
    return tf.convert_to_tensor(res, dtype="float32")


def reconstruction_loss_mdn(y_true, y_pred, gate_log_pi=None, expert_logits=None):
    """
    Keras 3 compatible MDN/MoE Bernoulli NLL.
    Uses only keras.ops (not tf.*) for KerasTensor compatibility.
    """
    if gate_log_pi is None or expert_logits is None:
        raise ValueError("reconstruction_loss_mdn requires gate_log_pi and expert_logits (got None).")

    # All operations use ops.* (not tf.*)
    y = ops.cast(y_true, "float32")
    if _rank(y) == 2:
        y = ops.expand_dims(y, axis=1)

    B = ops.shape(y)[0]
    T = ops.shape(y)[1]

    xlog = expert_logits
    rx = _rank(xlog)

    if rx == 3:
        xlog = ops.expand_dims(xlog, axis=1)
        rx = 4

    if rx is not None and rx != 4:
        raise ValueError(f"expert_logits rank must be 3 or 4; got rank={rx}")

    x_shape = getattr(xlog, "shape", None)
    y_shape = getattr(y, "shape", None)
    yT_static = None
    if y_shape is not None and len(y_shape) >= 2:
        yT_static = y_shape[1]

    if x_shape is not None and len(x_shape) == 4 and yT_static is not None and x_shape[1] == yT_static:
        x_tkd = ops.cast(xlog, "float32")
    else:
        x_tkd = ops.cast(ops.transpose(xlog, (0, 2, 1, 3)), "float32")

    K = ops.shape(x_tkd)[2]

    glp = gate_log_pi
    g_shape = getattr(glp, "shape", None)
    g_rank = None if g_shape is None else len(g_shape)

    logK = -ops.log(ops.cast(K, "float32"))
    glp_uniform = ops.ones((B, T, K), dtype="float32") * logK

    if g_rank == 2:
        glp = ops.expand_dims(ops.cast(glp, "float32"), axis=1)
        glp = ops.tile(glp, (1, T, 1))
    elif g_rank == 3:
        glp = ops.cast(glp, "float32")
        if g_shape is not None and g_shape[1] == 1:
            glp = ops.tile(glp, (1, T, 1))
        elif yT_static is not None and g_shape is not None and g_shape[2] == yT_static:
            glp = ops.transpose(glp, (0, 2, 1))
    else:
        glp = glp_uniform

    if g_shape is None:
        glp = glp_uniform

    labels = ops.expand_dims(ops.cast(y >= 0.5, "float32"), axis=2)
    logits = x_tkd

    zeros = ops.zeros_like(logits)
    relu_logits = ops.maximum(logits, zeros)
    neg_abs = -ops.abs(logits)
    bce_bits = relu_logits - logits * labels + ops.log1p(ops.exp(neg_abs))

    nll_expert = ops.sum(bce_bits, axis=-1)

    mdn_scope = _get_scope_for_key("mdn_scope", _LOSS_CFG.get("loss_scope", "all"))
    mdn_k = int(_LOSS_CFG.get("center_k", 0) or 0)
    mdn_scope = (mdn_scope or "all").lower()

    if mdn_scope != "all":
        c = _center_index(T)
        if mdn_scope == "center":
            nll_expert = nll_expert[:, c:c + 1, :]
            glp = glp[:, c:c + 1, :]
        elif mdn_scope == "center_k":
            kk = int(mdn_k or 0)
            lo = ops.maximum(0, c - kk)
            hi = ops.minimum(T, c + kk + 1)
            nll_expert = nll_expert[:, lo:hi, :]
            glp = glp[:, lo:hi, :]

    log_terms = glp - nll_expert
    m = ops.max(log_terms, axis=-1, keepdims=True)
    lse = ops.log(ops.sum(ops.exp(log_terms - m), axis=-1)) + ops.squeeze(m, axis=-1)
    nll = -lse

    # Fix: ops.mean returns a KerasTensor when mixed with Keras inputs.
    # tape.gradient (TF) requires a tf.Tensor. We explicit convert here.
    return ops.cast(ops.mean(nll), "float32")


# ---------------------------------------------------------------------
# KL + total loss
# ---------------------------------------------------------------------
def kl_divergence(z_mean, z_log_var):
    """KL divergence using only keras.ops"""
    z_mean = ops.cast(z_mean, "float32")
    z_log_var = ops.cast(z_log_var, "float32")
    kl = -0.5 * (1.0 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var))
    per_sample = _per_sample_mean_over_latent(kl)
    return ops.mean(per_sample)


def vae_loss(y_true, y_pred, z_mean, z_log_var, beta: float = 1.0):
    recon = reconstruction_loss(y_true, y_pred)
    kl = kl_divergence(z_mean, z_log_var)
    # Fix: Ensure output is a TF Tensor
    total = recon + ops.cast(beta, "float32") * kl
    return ops.cast(total, "float32"), recon, kl


def vae_loss_mdn(y_true, y_pred, z_mean, z_log_var, beta: float = 1.0, gate_log_pi=None, expert_logits=None):
    """MDN-aware VAE loss using keras.ops throughout"""
    recon = reconstruction_loss_mdn(y_true, y_pred, gate_log_pi=gate_log_pi, expert_logits=expert_logits)
    kl = kl_divergence(z_mean, z_log_var)
    # Fix: Ensure output is a TF Tensor
    total = recon + ops.cast(beta, "float32") * kl
    return ops.cast(total, "float32"), recon, kl