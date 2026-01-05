# training/losses.py
import tensorflow as tf
import numpy as np
from keras import ops

# ---------------------------------------------------------------------
# Global loss config (set once from runner / builder)
# ---------------------------------------------------------------------
_LOSS_CFG = {
    "recon_type": "bce",          # "bce" | "mse" | "bce_soft_value" | "bce_ieee_weighted"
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

    # IEEE-weighted BCE group multipliers (simple & stable)
    "ieee_weight_sign": 6.0,
    "ieee_weight_exp": 3.0,
    "ieee_weight_mant": 1.0,
}

# Soft-value warmup step counter
_SV_STEP = tf.Variable(0, dtype=tf.int64, trainable=False, name="soft_value_step")

# ---------------------------------------------------------------------
# CRITICAL FIX:
# Keep IEEE weights in a MODULE-SCOPE tf.Variable created eagerly.
# Never cache a tf.constant created inside a traced function.
# ---------------------------------------------------------------------
_IEEE_W_VAR = tf.Variable(tf.ones([32], dtype=tf.float32), trainable=False, name="ieee_bit_weights")


def _recompute_ieee_weight_vec_from_cfg() -> tf.Tensor:
    cfg = _LOSS_CFG
    ieee = cfg.get("ieee", {}) or {}

    s_i = int(ieee.get("sign_idx", 0))
    e0, e1 = int(ieee.get("exp_start", 1)), int(ieee.get("exp_end", 9))
    m0, m1 = int(ieee.get("mant_start", 9)), int(ieee.get("mant_end", 32))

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

    return tf.constant(w, dtype=tf.float32)


def configure_loss(cfg: dict):
    """Merge cfg into global loss config. Call once per run (before training)."""
    global _LOSS_CFG
    if not cfg:
        return

    for k, v in cfg.items():
        if k == "ieee" and isinstance(v, dict):
            _LOSS_CFG["ieee"].update(v)
        else:
            _LOSS_CFG[k] = v

    # Update the eager variable (safe under tf.function capture)
    try:
        _IEEE_W_VAR.assign(_recompute_ieee_weight_vec_from_cfg())
    except Exception:
        # last-resort: ignore; default weights remain ones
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
    ndim = ops.ndim(t)
    if ndim is None:
        if hasattr(t, "shape") and t.shape is not None and len(t.shape) >= 3:
            return ops.mean(t, axis=(1, 2))
        if hasattr(t, "shape") and t.shape is not None and len(t.shape) == 2:
            return ops.mean(t, axis=1)
        return t
    if ndim >= 3:
        return ops.mean(t, axis=(1, 2))
    if ndim == 2:
        return ops.mean(t, axis=1)
    return t


def _per_sample_mean_over_latent(t):
    ndim = ops.ndim(t)
    if ndim is None:
        if hasattr(t, "shape") and t.shape is not None and len(t.shape) == 3:
            return ops.mean(t, axis=(1, 2))
        if hasattr(t, "shape") and t.shape is not None and len(t.shape) == 2:
            return ops.mean(t, axis=1)
        return t
    if ndim == 3:
        return ops.mean(t, axis=(1, 2))
    if ndim == 2:
        return ops.mean(t, axis=1)
    return t


# ---------------------------------------------------------------------
# Base per-bit losses
# ---------------------------------------------------------------------
def _bce_per_bit(y_true, y_pred, eps=1e-7):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    return -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))


def _mse_per_bit(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return tf.square(y_true - y_pred)


# ---------------------------------------------------------------------
# Scope selection
# ---------------------------------------------------------------------
def _center_index(T: tf.Tensor) -> tf.Tensor:
    return tf.cast(T // 2, tf.int32)


def _apply_scope_timewise(per_elem_bt32: tf.Tensor, scope: str, center_k: int) -> tf.Tensor:
    scope = (scope or "all").lower()
    if per_elem_bt32.shape.rank != 3:
        return per_elem_bt32

    if scope == "all":
        return per_elem_bt32

    T = tf.shape(per_elem_bt32)[1]
    c = _center_index(T)

    if scope == "center":
        return per_elem_bt32[:, c:c + 1, :]

    if scope == "center_k":
        k = int(center_k or 0)
        if k <= 0:
            return per_elem_bt32[:, c:c + 1, :]
        lo = tf.maximum(0, c - k)
        hi = tf.minimum(T, c + k + 1)
        return per_elem_bt32[:, lo:hi, :]

    return per_elem_bt32


# ---------------------------------------------------------------------
# IEEE-weighted BCE (structure-aware without decoding floats)
# ---------------------------------------------------------------------
def _get_ieee_bit_weight_vec() -> tf.Tensor:
    # IMPORTANT: return the eager-captured Variable value, not a cached constant
    return tf.identity(_IEEE_W_VAR)


def _weighted_bce(y_true, y_pred, scope: str = "all", center_k: int = 0):
    per_elem = _bce_per_bit(y_true, y_pred)  # (B,T,32)
    if per_elem.shape.rank == 3:
        per_elem = _apply_scope_timewise(per_elem, scope=scope, center_k=center_k)

    w = _get_ieee_bit_weight_vec()  # (32,) via captured variable
    per_elem_w = per_elem * w

    per_sample = _per_sample_mean_over_time_bits(per_elem_w)
    return ops.mean(per_sample)


# ---------------------------------------------------------------------
# Soft IEEE decode for bce_soft_value (kept as-is)
# ---------------------------------------------------------------------
def _infer_padding_mask_from_y_true(y_true_bits):
    y = tf.cast(y_true_bits, tf.float32)
    if y.shape.rank == 2:
        return tf.ones((tf.shape(y)[0],), dtype=tf.float32)

    valid = tf.reduce_any(tf.not_equal(y, 0.0), axis=-1)  # (B,T)
    any_valid = tf.reduce_any(valid, axis=1)              # (B,)
    T = tf.shape(valid)[1]

    first = tf.argmax(tf.cast(valid, tf.int32), axis=1, output_type=tf.int32)

    valid_rev = tf.reverse(valid, axis=[1])
    last_rev = tf.argmax(tf.cast(valid_rev, tf.int32), axis=1, output_type=tf.int32)
    last = (T - 1) - last_rev

    idx = tf.range(T, dtype=tf.int32)[tf.newaxis, :]
    first_b = first[:, tf.newaxis]
    last_b = last[:, tf.newaxis]

    in_span = tf.logical_and(idx >= first_b, idx <= last_b)
    in_span = tf.logical_and(in_span, any_valid[:, tf.newaxis])
    return tf.cast(in_span, tf.float32)


def _clip_value(val, clip_abs: float):
    a = tf.constant(float(clip_abs), tf.float32)
    return tf.clip_by_value(val, -a, a)


def _clip_error(d, clip_abs: float):
    a = float(clip_abs)
    if not a or a <= 0:
        return d
    a_t = tf.constant(a, tf.float32)
    return tf.clip_by_value(d, -a_t, a_t)


def _soft_ieee754_value(bits_or_probs):
    cfg = _LOSS_CFG["ieee"]
    s_i = int(cfg["sign_idx"])
    e0, e1 = int(cfg["exp_start"]), int(cfg["exp_end"])
    m0, m1 = int(cfg["mant_start"]), int(cfg["mant_end"])
    bias = tf.constant(float(cfg["exp_bias"]), tf.float32)
    exp_min = tf.constant(float(cfg["exp_min"]), tf.float32)
    exp_max = tf.constant(float(cfg["exp_max"]), tf.float32)

    p = tf.cast(bits_or_probs, tf.float32)

    sign_bit = p[..., s_i]
    exp_bits = p[..., e0:e1]
    man_bits = p[..., m0:m1]

    sign = 1.0 - 2.0 * sign_bit

    exp_w = tf.constant([128, 64, 32, 16, 8, 4, 2, 1], tf.float32)
    exp_int = tf.tensordot(exp_bits, exp_w, axes=[[-1], [0]])
    exp_int = tf.clip_by_value(exp_int, exp_min, exp_max)
    exp_unbiased = exp_int - bias

    man_w = tf.constant([2.0 ** (-(j + 1)) for j in range(23)], tf.float32)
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
    s = tf.constant(scale, tf.float32)
    return true_val / s, pred_val / s


def _lambda_with_warmup(base_lambda: float):
    warmup_steps = int(_LOSS_CFG.get("soft_value_warmup_steps", 0) or 0)
    if warmup_steps <= 0:
        return tf.constant(float(base_lambda), tf.float32)

    step = tf.cast(_SV_STEP, tf.float32)
    ws = tf.constant(float(warmup_steps), tf.float32)
    frac = tf.clip_by_value(step / ws, 0.0, 1.0)
    return tf.constant(float(base_lambda), tf.float32) * frac


def _soft_value_huber(y_true_bits, y_pred_probs, delta=1.0):
    true_val = _soft_ieee754_value(y_true_bits)
    pred_val = _soft_ieee754_value(y_pred_probs)
    true_u, pred_u = _maybe_normalize_values(true_val, pred_val)

    d = pred_u - true_u
    d = _clip_error(d, float(_LOSS_CFG.get("soft_value_clip_err_abs", 0.0)))

    abs_d = tf.abs(d)
    delta = tf.constant(float(delta), tf.float32)
    hub = tf.where(abs_d <= delta, 0.5 * tf.square(d), delta * (abs_d - 0.5 * delta))

    scope = str(_LOSS_CFG.get("soft_value_scope", "center")).lower()

    if hub.shape.rank == 1:
        return ops.mean(hub)

    use_mask = bool(_LOSS_CFG.get("soft_value_use_padding_mask", True))
    mask = _infer_padding_mask_from_y_true(y_true_bits) if use_mask else tf.ones_like(hub, tf.float32)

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
    every = int(_LOSS_CFG.get("soft_value_debug_every", 200) or 200)
    step = tf.cast(_SV_STEP, tf.int64)
    do_print = tf.equal(step % tf.cast(every, tf.int64), 0)
    tf.cond(
        do_print,
        lambda: (tf.print("[loss] step=", step, " bce=", bce_scalar, " sv=", sv, " lam=", lam_eff, " lam*sv=", lam_eff * sv), tf.no_op())[1],
        lambda: tf.no_op(),
    )


# ---------------------------------------------------------------------
# Public recon loss selector
# ---------------------------------------------------------------------
def reconstruction_loss(y_true, y_pred):
    mode = str(_LOSS_CFG.get("recon_type", "bce")).lower()
    scope = str(_LOSS_CFG.get("loss_scope", _LOSS_CFG.get("soft_value_scope", "all"))).lower()
    k = int(_LOSS_CFG.get("center_k", _LOSS_CFG.get("soft_value_center_k", 0)) or 0)

    if mode == "mse":
        per_elem = _mse_per_bit(y_true, y_pred)
        if per_elem.shape.rank == 3:
            per_elem = _apply_scope_timewise(per_elem, scope=scope, center_k=k)
        per_sample = _per_sample_mean_over_time_bits(per_elem)
        return ops.mean(per_sample)

    if mode == "bce_ieee_weighted":
        return _weighted_bce(y_true, y_pred, scope=scope, center_k=k)

    if mode == "bce_soft_value":
        per_elem = _bce_per_bit(y_true, y_pred)
        if per_elem.shape.rank == 3:
            per_elem = _apply_scope_timewise(per_elem, scope=scope, center_k=k)
        per_sample = _per_sample_mean_over_time_bits(per_elem)
        bce_scalar = ops.mean(per_sample)

        base_lam = float(_LOSS_CFG.get("soft_value_lambda", 0.1))
        lam_eff = _lambda_with_warmup(base_lam)

        delta = float(_LOSS_CFG.get("huber_delta", 1.0))
        sv = _soft_value_huber(y_true, y_pred, delta=delta)

        _maybe_debug_print(bce_scalar, sv, lam_eff)

        try:
            _SV_STEP.assign_add(1)
        except Exception:
            pass

        return bce_scalar + lam_eff * sv

    # default BCE
    per_elem = _bce_per_bit(y_true, y_pred)
    if per_elem.shape.rank == 3:
        per_elem = _apply_scope_timewise(per_elem, scope=scope, center_k=k)
    per_sample = _per_sample_mean_over_time_bits(per_elem)
    return ops.mean(per_sample)


# ---------------------------------------------------------------------
# KL + total loss
# ---------------------------------------------------------------------
def kl_divergence(z_mean, z_log_var):
    z_mean = tf.cast(z_mean, tf.float32)
    z_log_var = tf.cast(z_log_var, tf.float32)
    kl = -0.5 * (1.0 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var))
    per_sample = _per_sample_mean_over_latent(kl)
    return ops.mean(per_sample)


def vae_loss(y_true, y_pred, z_mean, z_log_var, beta: float = 1.0):
    recon = reconstruction_loss(y_true, y_pred)
    kl = kl_divergence(z_mean, z_log_var)
    total = recon + float(beta) * kl
    return total, recon, kl
